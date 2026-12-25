"""plastic_8k_2l_e3c.py — E3c: capture-gated engram consolidation.

Card t_c4f1e540. Isolated add-on over frozen parents `plastic_8k.py` (t_b68d52d0),
`plastic_8k_2l.py` (t_247094ac), `plastic_8k_2l_e2.py` (t_f70a94e0),
`plastic_8k_2l_e2c.py` (t_7da4e6d9), `plastic_8k_2l_e3.py` (t_ae000ebd; E3) and
`plastic_8k_2l_e3b.py` (t_ec1f5139; E3b). Parents are imported READ-ONLY and never modified.
Pre-registered in `plastic_8k_2l_e3c_protocol.md` + `configs/plastic_8k_2l_e3c.json` BEFORE any
fast or exploratory-mid training or evaluation.

What E3c tests
--------------
E3 exploratory mid (20M, single seed, exploratory): fast engram delivery 85.52% true (vs
plain 12.33%) and slow_only 30.00% (vs matched-extra-token control 12.60%), but the matched
control reached 100.00% true -> -14.48 pp `HARM_REGRESSION`; the slow-term CE gradient flowed
through `q` and the content gate and collapsed the sparse key geometry (write novelty 0.576,
16.6% of writes overwriting, read s_max 0.906).

E3b exploratory mid: stop-grading `q`/`gate` (and, in `frozen-fast`, `w_out`) restored fast
true delivery to 100.00% and key separation (write cos 0.12 -> 0.0075) but `slow_only` fell to
12.52% / 12.89% (matched 12.60%, ns). Crucially the E3b diagnostic `slow_only_matched` (slow
direction rescaled to the fast readout amplitude) reached 98.66% / 97.97%: the consolidated
slow adapter was intact, but the slow readout amplitude (slow_r_norm ~ 0.001 vs fast ~ 1.0)
was 3 orders of magnitude below the fast readout, so the slow-only plug could not decode.

E3c keeps the E3 fast engram bank, taskbed, stream, init and budgets identical and changes ONLY
the slow system:

  * slow consolidation is EVENT/CAPTURE-DRIVEN (E4-style cascade, ported to the E3 rank-16
    slow basis): each engram write event deposits an eligibility trace e; a saturating
    soft-threshold induces an intermediate tag tau that decays with a capture window W = 256
    tokens (= one chunk); at a pre-registered capture event the tag is transferred into the
    per-episode slow adapter w2 (rank 16 over the fixed E3 basis W1) and the tag is consumed.
    There is NO gradient replay of engram entries and NO inner SGD in E3c.
  * slow readout is ISOLATED from the fast branch and amplitude-calibrated: q, gate and the
    shared decoder w_out are stop-grad for the slow term and the slow readout direction is
    normalised to the fast readout's natural unit amplitude (value codes are L2-normalised and
    the fast readout is a convex top-2 combination, so ||r_fast|| ~ 1). The slow term therefore
    sends ZERO CE gradient into every parameter; its quality is purely the consolidated w2.

Variants (3 new arms, 0 new parameters -> 7,066,922 total, +280,106 added, same as E3/E3b):

  e3c-capture-slow     (PRIMARY)  capture event = write-phase -> read-phase episode boundary
          (first token of chunk 1, global pos 256; all 8 writes at pos 2..16 are in-window,
          tag decayed by exp(-lag/256) = 0.37-0.39); S_t = 1; tag -> w2 transfer.
  e3c-capture-learned  (SECONDARY) no boundary marker: endogenous capture at each engram write
          event whose write novelty n_t >= 0.5 (n_t = clamp(1 - max_sim_before_write); equivalently
          the E3 novelty-allocation threshold tau_alloc = 0.5); S_t = 1[n_t >= 0.5]; tag -> w2.
  e3c-capture-off      (CONTROL)   identical bank, cascade and isolated readout; transfer
          ablated (S_t = 0 everywhere) -> w2 stays bitwise zero -> slow_only at chance.

Reference arms reused READ-ONLY (never retrained here; sha256 verified in `refs`/audit):
E3: `2l-p0` (6,786,816), `2l-p1` (7,574,800), `e3-engram-replay` (7,066,922),
`e3-engram-matched` (7,066,922); E3b: `e3b-replay-detach`, `e3b-replay-frozen-fast`,
`e3b-replay-signal` (7,066,922).

Co-primary endpoints (Holm m = 2; primary arm e3c-capture-slow):
  E-A  fast `true` delivery non-inferior to read-only E3b mid `e3b-replay-detach` (100.00%):
       non-inferiority margin -2.0 pp; cleared iff diff_pp >= -2.0 AND 95% cluster AND task
       bootstrap CIs have lower bound > -2.0 pp AND one-sided paired cluster-bootstrap
       non-inferiority p < .05 after Holm (m=2). Exact McNemar reported.
  E-B  `slow_only` consolidation > read-only E3 matched-extra-token control
       `e3-engram-matched` (12.60%): cleared iff diff > 0 AND both 95% CIs exclude 0 AND exact
       two-sided McNemar Holm p < .05 AND winner >= 25% (2x chance informative floor).

Budgets: fast 300 steps x 4,096 = 1,228,800 tokens (pre-registered smoke/learnability gate;
label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE); exploratory mid 4,883 steps x 4,096 =
20,000,768 tokens (EXPLORATORY, NOT pre-registered, isolated snapshot; only if the fast
learnability gate passes and only on a rental GPU operated by the user).

Subcommands
  refs          verify read-only E3/E3b reference evals + parent hashes
  snapshot-mid  write isolated mid snapshot (hashes + code copy)
  audit         layout/train-dev/probe/leakage + gradient-path + capture-invariance audit
  probe         no-state predictability probe -> runs/plastic_8k_2l_e3c/probe_e3c.json
  train         --arm <arm> --budget fast|mid [--resume] [--max-seconds S] [--max-steps N] [--device cuda]
  eval          --arm <arm> --budget ... [--plug fast_off|slow_off|gateoff] [--device cuda]
  summarize     --budget fast|mid -> plastic_8k_2l_e3c_results_<budget>.{json,md}
  smoke         4-step GPU smoke per new arm (timing/VRAM) -> runs/plastic_8k_2l_e3c/smoke/
  sanity        tiny CPU loss/bank/capture/readout checks -> runs/plastic_8k_2l_e3c/sanity.json
  gradprobe     gradient-path + capture-invariance audit -> runs/plastic_8k_2l_e3c/gradprobe.json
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
import plastic_8k_2l_e3 as e3  # noqa: E402
import plastic_8k_2l_e3b as e3b  # noqa: E402
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
CARD = "t_c4f1e540"
PARENT_E3_CARD = e3.CARD              # t_ae000ebd
PARENT_E3B_CARD = e3b.CARD            # t_ec1f5139
PROTOCOL = "plastic_8k_2l_e3c_protocol.md"

ART = ROOT / "runs" / "plastic_8k_2l_e3c"
FAST_DIR = ART / "fast"
MID_DIR = ART / "exploratory_mid_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e3c.json"
PROBE_PATH = ART / "probe_e3c.json"
GRADPROBE_PATH = ART / "gradprobe.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e3c.json"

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

HOLM_M = 2
NI_MARGIN_PP = -2.0                   # E-A non-inferiority margin vs E3b detach (98% of 100%)

# ---- engram geometry (identical to E3; read from E3 constants) ----
EN_DK, EN_KWTA, EN_DV = e3.EN_DK, e3.EN_KWTA, e3.EN_DV
EN_SLOTS, EN_TOPK_READ, EN_TEMP, EN_CLEANUP_K = e3.EN_SLOTS, e3.EN_TOPK_READ, e3.EN_TEMP, e3.EN_CLEANUP_K
EN_GATE_HIDDEN, EN_SLOW_RANK = e3.EN_GATE_HIDDEN, e3.EN_SLOW_RANK
EN_W1_STD, EN_TAU_ALLOC, EN_TAU_OVERWRITE = e3.EN_W1_STD, e3.EN_TAU_ALLOC, e3.EN_TAU_OVERWRITE
SLOW_SCALE_INIT = e3.SLOW_SCALE_INIT

# ---- capture cascade constants (E4 rule; pre-registered) ----
CS_TAU_E = 4.0            # fast eligibility trace timescale (tokens)
CS_WINDOW = 256.0         # intermediate tag window W (tokens) = CTX; tag survives one chunk
CS_TAU_SLOW = 4096.0      # slow weight decay timescale (tokens)
CS_IND_KAPPA = 4.0        # soft-threshold tag induction slope
CS_IND_THETA = 0.25       # soft-threshold tag induction threshold
CS_ETA_E = 1.0
CS_ETA_CAPTURE = 1.0
CS_NOV_THRESHOLD = 0.5    # = E3 tau_alloc (novel allocation vs overwrite); capture-learned S_t
SLOW_READ_AMP = 1.0       # fixed natural amplitude of the isolated slow readout (||r_fast|| ~ 1)
BOUNDARY_POS = CTX        # 256: write-phase -> read-phase episode boundary (first token chunk 1)

WRITE_POSITIONS = [WRITE_START + 2 * i + 1 for i in range(N_PAIRS)]        # 2,4,...,16 (value pos)
BOUNDARY_LAGS = [BOUNDARY_POS - p for p in WRITE_POSITIONS]                # 254,252,...,240

# ---- budgets (identical to E3/E3b) ----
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
           "only, NOT semantic evidence about capture-gated consolidation."),
    MID: ("EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens, "
          "isolated snapshot, single seed 20261224; directional probe only, NOT "
          "pre-registered evidence."),
}

# ---- arms ----
PLAIN_REF = "2l-p0"
DENSE_REF = "2l-p1"
REF_REPLAY = "e3-engram-replay"
REF_MATCHED = "e3-engram-matched"
REF_DETACH = "e3b-replay-detach"
REF_FROZEN = "e3b-replay-frozen-fast"
REF_SIGNAL = "e3b-replay-signal"
E3_REFS = (PLAIN_REF, DENSE_REF, REF_REPLAY, REF_MATCHED)
E3B_REFS = (REF_DETACH, REF_FROZEN, REF_SIGNAL)
NEW_ARMS = ("e3c-capture-slow", "e3c-capture-learned", "e3c-capture-off")
ARMS = E3_REFS + E3B_REFS + NEW_ARMS
PRIMARY = "e3c-capture-slow"
SECONDARY_ARMS = ("e3c-capture-learned",)
CONTROL_ARMS = ("e3c-capture-off",)
FAST_ARMS = ARMS
MID_ARMS = ARMS
ENGRAM_ARMS = (REF_REPLAY, REF_MATCHED) + NEW_ARMS
PLUGS = ("fast_off", "slow_off", "gateoff")

ARM_ENGRAM = {
    "e3c-capture-slow": {"variant": "capture_slow", "capture_mode": "boundary"},
    "e3c-capture-learned": {"variant": "capture_learned", "capture_mode": "novelty"},
    "e3c-capture-off": {"variant": "capture_off", "capture_mode": "off"},
}

VARIANT_CARDS = {
    "capture_slow": {
        "arm": "e3c-capture-slow", "role": "PRIMARY confirmatory candidate",
        "capture_mode": "boundary",
        "capture_event": ("write-phase -> read-phase episode boundary (first token of chunk 1, "
                          f"global pos {BOUNDARY_POS}; 8 engram writes at pos 2..16, lags "
                          f"{min(BOUNDARY_LAGS)}..{max(BOUNDARY_LAGS)} tokens, in-window tag "
                          f"decay exp(-lag/{int(CS_WINDOW)}) = 0.37-0.39)"),
        "capture_signal": "S_t = 1 at the boundary event",
        "slow_consolidation": ("E4 cascade: write event updates eligibility e (tau_e=4) and "
                               "soft-threshold tag tau (kappa=4, theta=0.25, window W=256); at "
                               "capture w2 <- w2*exp(-dt/4096) + 1.0*tau_now; tag consumed"),
        "replay_used": False,
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout amplitude",
                          "w_out.weight in slow readout decode",
                          "k_all/v_all in the tag/capture trace (bank keys/vals/occ/util untouched)"],
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())"),
        "slow_term_gradient_reaches": [],
        "slow_term_gradient_zero": ["ALL parameters (w_k, ln_k, ln_v, w_v, cleanup, gate_mlp, "
                                    "w_out, slow_scale, tok_emb/backbone, bank keys/values, "
                                    "W1 buffer, w2 state, tag state)"],
    },
    "capture_learned": {
        "arm": "e3c-capture-learned", "role": "SECONDARY mechanism candidate",
        "capture_mode": "novelty",
        "capture_event": ("endogenous: each engram write event whose write novelty "
                          f"n_t = clamp(1 - max_sim_before_write, 0.05, 1) >= {CS_NOV_THRESHOLD} "
                          "(= E3 tau_alloc: novel allocation rather than overwrite); no boundary "
                          "marker"),
        "capture_signal": f"S_t = 1[n_t >= {CS_NOV_THRESHOLD}] per write event",
        "slow_consolidation": ("same E4 cascade as e3c-capture-slow, captured per novel write "
                               "event; tag consumed at each capture"),
        "replay_used": False,
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout amplitude",
                          "w_out.weight in slow readout decode",
                          "k_all/v_all in the tag/capture trace (bank keys/vals/occ/util untouched)"],
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())"),
        "slow_term_gradient_reaches": [],
        "slow_term_gradient_zero": ["ALL parameters (same isolation as e3c-capture-slow)"],
    },
    "capture_off": {
        "arm": "e3c-capture-off", "role": "CONTROL (capture-transfer ablation)",
        "capture_mode": "off",
        "capture_event": "none: identical bank, cascade trace and isolated readout; transfer ablated",
        "capture_signal": "S_t = 0 everywhere -> w2 stays bitwise zero",
        "slow_consolidation": "ablated (w2 = 0; slow readout identically zero)",
        "replay_used": False,
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout amplitude",
                          "w_out.weight in slow readout decode",
                          "k_all/v_all in the tag/capture trace (bank keys/vals/occ/util untouched)"],
        "slow_readout": ("r_slow = gate.detach() * normalize(0) * 1.0 = 0; "
                         "out = F.linear(r_fast, W_out)"),
        "slow_term_gradient_reaches": [],
        "slow_term_gradient_zero": ["ALL parameters (same isolation as e3c-capture-slow)"],
    },
}

REF_DESC = {
    PLAIN_REF: {"status": "REUSED_E3_REF_READ_ONLY", "layout": "plain", "kind": "none",
                "replay_mode": None, "variant": None, "ref_source": "E3"},
    DENSE_REF: {"status": "REUSED_E3_REF_READ_ONLY", "layout": "fill", "kind": "bio",
                "replay_mode": None, "variant": None, "ref_source": "E3"},
    REF_REPLAY: {"status": "REUSED_E3_REF_READ_ONLY", "layout": "engram", "kind": "engram",
                 "replay_mode": "engram", "variant": "e3", "ref_source": "E3"},
    REF_MATCHED: {"status": "REUSED_E3_REF_READ_ONLY", "layout": "engram", "kind": "engram",
                  "replay_mode": "random", "variant": "e3", "ref_source": "E3"},
    REF_DETACH: {"status": "REUSED_E3B_REF_READ_ONLY", "layout": "engram", "kind": "engram",
                 "replay_mode": "engram", "variant": "detach", "ref_source": "E3b"},
    REF_FROZEN: {"status": "REUSED_E3B_REF_READ_ONLY", "layout": "engram", "kind": "engram",
                 "replay_mode": "engram", "variant": "frozen_fast", "ref_source": "E3b"},
    REF_SIGNAL: {"status": "REUSED_E3B_REF_READ_ONLY", "layout": "engram", "kind": "engram",
                 "replay_mode": "engram", "variant": "signal", "ref_source": "E3b"},
}

# pre-registered E3 parent file hashes (read-only parents must be unchanged)
E3_EXPECTED_SHA256 = dict(e3b.E3_EXPECTED_SHA256)
E3B_EXPECTED_SHA256 = {
    "plastic_8k_2l_e3b.py": "a8b5cec06436fd070ac43174d3b32dd2d3a75a55ff4cba7a71d36c2890156774",
    "configs/plastic_8k_2l_e3b.json": "dc15e2f9188cf46151a4ef78b97d32cb639390e13b88cc1e379fdc12cd5f6c51",
    "plastic_8k_2l_e3b_protocol.md": "2eece52cf3f48bf574816dbaf6154bb686ebc467654cd2461b0f069158ac9884",
}

# pre-registered reference eval hashes (read-only)
E3_REF_EVAL_SHA256 = dict(e3b.REF_EVAL_SHA256)
E3B_REF_EVAL_SHA256 = {
    "fast/e3b-replay-detach": "ebabd24002fed9d22c7ba66c1f1cad53d7068fb7ad53486e2a057c968d2d1554",
    "fast/e3b-replay-frozen-fast": "07ed2f781e31dddde623faf1137349182c4de0e0e521535746b12f284f98eac4",
    "fast/e3b-replay-signal": "6e923d029bbae526151754233b0fa66c00423d6554933531fd8988540b023d02",
    "mid/e3b-replay-detach": "6a42ee4a3c96b10992a651c2bf9942b2afac13126e0f32a4d939aeb2499e10a0",
    "mid/e3b-replay-frozen-fast": "bce817f8daa1865ed4cadf912558856776c04e551577e714516b643649a9be7d",
    "mid/e3b-replay-signal": "06279e4c1407cb6bf97be830a3b36bd57c0193e41f6c500048a80900bee5882d",
}
# expected accuracies (guard against file swaps)
E3_REF_EXPECTED_ACC = dict(e3b.REF_EXPECTED_ACC)
E3B_REF_EXPECTED_ACC = {
    ("mid", REF_DETACH, "true"): 1.0,
    ("mid", REF_DETACH, "slow_only"): 0.125244,
    ("mid", REF_DETACH, "fast_only"): 1.0,
    ("mid", REF_FROZEN, "true"): 1.0,
    ("mid", REF_FROZEN, "slow_only"): 0.128906,
    ("mid", REF_SIGNAL, "true"): 1.0,
    ("mid", REF_SIGNAL, "slow_only"): 0.148926,
    ("fast", REF_DETACH, "true"): 1.0,
    ("fast", REF_DETACH, "slow_only"): 0.124268,
    ("fast", REF_FROZEN, "true"): 1.0,
    ("fast", REF_FROZEN, "slow_only"): 0.119385,
    ("fast", REF_SIGNAL, "true"): 1.0,
    ("fast", REF_SIGNAL, "slow_only"): 0.115234,
}

# gradient-path expectations (slow-term-only CE, e3c variant): the isolated slow readout must
# send ZERO gradient into every parameter. The backbone ALWAYS gets CE gradient through the
# LM head residual path x_out = x + const, exactly as with the engram readout zeroed (gateoff),
# so the isolation claim is on all engram parameters + exact equality of slow-term-only and
# readout-cut gradients on every tensor.
FAST_GRAD_NONZERO_ENGRAM = e3b.FAST_GRAD_NONZERO_ENGRAM
SLOW_GRAD_EXPECTED_ENGRAM = []

GATE_SELECTIVITY_MAX = 0.25            # no_write and mask_key top-1 ceiling (2x chance)
INFORMATIVE_FLOOR = 0.25               # 2x chance


def comparisons_for(arm: str):
    """Co-primary comparison family (Holm m=2) for one candidate arm."""
    return (
        (arm, REF_DETACH, "true",
         f"E-A fast true delivery non-inferior to E3b detach {REF_DETACH} (margin {NI_MARGIN_PP:+.1f} pp)"),
        (arm, REF_MATCHED, "slow_only",
         f"E-B slow_only consolidation vs matched-extra-token control {REF_MATCHED} (>=25% floor)"),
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


def ref_kind(arm: str):
    if arm in E3_REFS:
        return "e3"
    if arm in E3B_REFS:
        return "e3b"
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
    return (ROOT / f"plastic_8k_2l_e3c_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e3c_results_{budget}.md")


def ref_eval_path(budget: str, arm: str) -> Path:
    k = ref_kind(arm)
    if k == "e3":
        base = e3.FAST_DIR if budget == FAST else e3.MID_DIR
        return base / "evals" / f"eval_{arm}.json"
    if k == "e3b":
        base = e3b.FAST_DIR if budget == FAST else e3b.MID_DIR
        return base / "evals" / f"eval_{arm}.json"
    return evals_dir(budget) / f"eval_{arm}.json"


def ref_train_path(budget: str, arm: str) -> Path:
    k = ref_kind(arm)
    if k == "e3":
        base = e3.FAST_DIR if budget == FAST else e3.MID_DIR
    elif k == "e3b":
        base = e3b.FAST_DIR if budget == FAST else e3b.MID_DIR
    else:
        return train_dir(budget, arm) / "train.json"
    return base / arm / "train.json"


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
    tb["card_e3c"] = CARD
    tb["identical_to_e3"] = True
    return tb


def capture_spec() -> dict:
    return {
        "cascade": "E4 tag-and-capture rule in the E3 rank-16 slow basis (R=16, dv=64)",
        "tau_e": CS_TAU_E, "window": CS_WINDOW, "tau_slow": CS_TAU_SLOW,
        "ind_kappa": CS_IND_KAPPA, "ind_theta": CS_IND_THETA,
        "eta_e": CS_ETA_E, "eta_capture": CS_ETA_CAPTURE, "nov_threshold": CS_NOV_THRESHOLD,
        "slow_read_amp": SLOW_READ_AMP,
        "boundary_pos": BOUNDARY_POS, "write_positions": WRITE_POSITIONS,
        "write_to_boundary_lags": BOUNDARY_LAGS,
        "boundary_tag_decay": [round(math.exp(-l / CS_WINDOW), 4) for l in BOUNDARY_LAGS],
        "tag_rule": ("write event: f = k @ W1 (rank-16); e <- e*exp(-dt/tau_e) + eta_e*(f outer v); "
                     "g_ind = e*sigmoid(kappa*(|e|-theta)); tau <- tau*exp(-dt/W) + g_ind"),
        "capture_transfer": ("w2 <- w2*exp(-dt/tau_slow) + eta_capture*S_t*tau_now; capture "
                             "consumes the tag (tau <- 0); bank keys/vals/occ/util untouched"),
        "capture_signals": {
            "boundary": f"S_t = 1 at first token of chunk 1 (global pos {BOUNDARY_POS})",
            "novelty": f"S_t = 1[write_novelty_t >= {CS_NOV_THRESHOLD}] at each write event",
            "off": "S_t = 0 everywhere (transfer ablated; w2 stays zero)",
        },
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())"),
        "inner_replay_used": False,
        "note": ("E3c replaces E3's utility-weighted inner replay with an event/capture-driven "
                 "local transfer (no inner SGD, no replay CE) and normalises the slow readout "
                 "so it is readable standalone at the fast readout's natural unit amplitude."),
    }


def engram_spec(tiny: bool = False, arm: str = None) -> dict:
    out = dict(e3.engram_spec(tiny=tiny))
    out["slow_consolidation"] = "capture-gated (E3c); E3 inner replay NOT used"
    out["slow_readout_amp"] = SLOW_READ_AMP
    out["capture"] = {k: v for k, v in capture_spec().items() if k not in ("slow_readout",)}
    if arm is not None and arm in ARM_ENGRAM:
        out.update(ARM_ENGRAM[arm])
    return out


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
    # capture cascade (replaces the E3 inner replay of 1152 FLOPs/token)
    write_feat = n_write_pos * (2 * dk * R)
    outer = n_write_pos * (2 * R * dv)
    induction = n_write_pos * (5 * R * dv)
    elig_upd = n_write_pos * (3 * R * dv)
    capture_transfer = 3 * R * dv            # one capture event per episode (boundary mode)
    cascade = write_feat + outer + induction + elig_upd + capture_transfer
    extra = (enc + read + cascade) / float(EP_LEN)
    e3_replay_flops = n_write_pos and int(round(e3e["engram_flops_breakdown_per_token"]["replay"]))
    return {
        "engram_added_params": en_params,
        "new_params_vs_e3": 0,
        "all_variants_same_params_and_flops": True,
        "dense_parent_added_params": int(e3e["dense_parent_added_params"]),
        "engram_total_params": int(e3e["engram_total_params"]),
        "engram_flops_per_token_amortized": int(round(extra)),
        "engram_flops_breakdown_per_token": {
            "encode": round(enc / EP_LEN, 1), "read_cleanup": round(read / EP_LEN, 1),
            "capture_cascade": round(cascade / EP_LEN, 1),
            "capture_breakdown": {
                "write_feature": round(write_feat / EP_LEN, 1), "outer": round(outer / EP_LEN, 1),
                "soft_threshold_induction": round(induction / EP_LEN, 1),
                "eligibility_tag_update": round(elig_upd / EP_LEN, 1),
                "capture_transfer": round(capture_transfer / EP_LEN, 1)}},
        "e3_engram_added_flops_per_token": int(e3e["engram_flops_per_token_amortized"]),
        "e3_replay_flops_per_token": int(e3_replay_flops or 0),
        "base_plain_flops_per_token": int(base["total"]),
        "engram_total_flops_per_token": int(round(base["total"] + extra)),
        "dense_parent_total_flops_per_token": int(e3e["dense_parent_total_flops_per_token"]),
        "dense_parent_plastic_flops_per_token": dense_plastic_flops,
        "engram_added_flops_ratio_vs_dense_plastic": round(extra / max(dense_plastic_flops, 1), 4),
        "engram_fast_bank_state_floats_capacity": int(EN_SLOTS * (EN_KWTA + EN_DV)),
        "engram_fast_bank_state_floats_active_8slots": int(N_PAIRS * (EN_KWTA + EN_DV)),
        "engram_slow_state_floats_per_episode": int(R * EN_DV),
        "engram_cascade_state_floats_per_episode": int(2 * R * EN_DV),
        "engram_total_slow_state_floats_per_episode": int(3 * R * EN_DV),
        "engram_fixed_basis_floats": int(EN_DK * R),
        "dense_parent_fast_state_floats": int(e3e["dense_parent_fast_state_floats"]),
        "active_position_fraction": round(n_key_pos / float(EP_LEN), 5),
        "key_support_fraction": round(EN_KWTA / float(EN_DK), 5),
        "note": ("analytic matmul counts (2 x MACs) amortized over the 512-token episode; E3c "
                 "replaces the E3 inner replay (1152 FLOPs/token) with the capture cascade "
                 f"({round(cascade / EP_LEN, 1)} FLOPs/token); Python loop overhead is not in "
                 "FLOPs (measured wall-clock reported in results)."),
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


# ============================================================ capture-gated engram layer
class EngramLayerE3c(e3.EngramLayer):
    """E3 EngramLayer + E4-style tag->capture slow consolidation + isolated slow readout.

    0 new parameters (the parameter/buffer set is exactly E3's). The fast engram bank
    (keys/vals/occ/util), allocation, read cleanup and content gate are byte-for-byte the E3
    rule. `_replay` is inherited but NEVER called in E3c.
    """

    VARIANTS = ("capture_slow", "capture_learned", "capture_off")
    CAPTURE_MODES = {"capture_slow": "boundary", "capture_learned": "novelty",
                     "capture_off": "off"}

    def __init__(self, d, tok_emb, variant="capture_slow", **kwargs):
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown E3c variant {variant}")
        super().__init__(d, tok_emb, **kwargs)
        self.variant = str(variant)
        self.capture_mode = self.CAPTURE_MODES[self.variant]

    # ---- isolated, fully stop-gradient slow readout (pure geometric readout of w2) ----
    def slow_readout(self, q, gate, w2, r_ref=None, flags=None):
        feat_s = torch.einsum("md,dr->mr", q.detach(), self.slow_w1.detach())
        r_slow_raw = torch.einsum("mr,mrv->mv", feat_s, w2.detach())
        r_slow_unit = F.normalize(r_slow_raw, dim=-1, eps=1e-8)
        amp = SLOW_READ_AMP
        if flags and flags.get("slow_amp") == "match" and r_ref is not None:
            amp = r_ref.detach().norm(dim=-1, keepdim=True)
        r_slow = gate.detach().unsqueeze(-1) * r_slow_unit * amp
        if flags and flags.get("slow") == "off":
            r_slow = torch.zeros_like(r_slow)
        return r_slow, r_slow_raw

    def _dense_write_pair_cos(self, prev, wk_pos):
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

        # ---- boundary capture: fires at the first forward call after a chunk with writes ----
        if (
            state is not None
            and self.capture_mode == "boundary"
            and bool(pending.any())
        ):
            t_b = float(t_off)
            pm = pending
            t_b_t = torch.full_like(t_t, t_b)
            dt_t = (t_b_t - t_t).clamp(min=0.0)
            tau_now = tau_tr * torch.exp(-dt_t / CS_WINDOW).view(B, 1, 1)
            dt_w = (t_b_t - t_w).clamp(min=0.0)
            w2 = w2 * torch.exp(-dt_w / CS_TAU_SLOW).view(B, 1, 1)
            w2 = torch.where(pm.view(B, 1, 1), w2 + CS_ETA_CAPTURE * tau_now, w2)
            tau_tr = torch.where(pm.view(B, 1, 1), torch.zeros_like(tau_tr), tau_tr)
            t_t = torch.where(pm, t_b_t, t_t)
            t_w = torch.where(pm, t_b_t, t_w)
            n_captures += int(pm.sum().item())
            _acc("cap_tag_norm", tau_now[pm].flatten(1).norm(dim=1))
            _acc("cap_decay", torch.exp(-dt_t / CS_WINDOW)[pm])
            _acc("cap_w2_norm", w2[pm].flatten(1).norm(dim=1))
            pending = torch.zeros_like(pending)

        # ---- encode key codes at content-triggered positions (same as E3) ----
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

        # ---- sparse novel allocation / overwrite (write chunk; identical to E3) ----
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
        if w_idx.numel():
            pos_list = sorted(set(int(t) for t in w_idx[:, 1].tolist()))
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
                # 3. endogenous novelty capture (capture-learned only)
                if self.capture_mode == "novelty":
                    S = (nov_by_pos[t] >= CS_NOV_THRESHOLD).float() * m.float()
                    cap = S > 0.5
                    if bool(cap.any()):
                        tau_cap = tau_tr
                        dt_w = (tg - t_w).clamp(min=0.0)
                        dec_w = torch.where(cap, torch.exp(-dt_w / CS_TAU_SLOW),
                                            torch.ones_like(t_w))
                        w2 = w2 * dec_w.view(B, 1, 1)
                        w2 = torch.where(cap.view(B, 1, 1), w2 + CS_ETA_CAPTURE * tau_cap, w2)
                        tau_tr = torch.where(cap.view(B, 1, 1), torch.zeros_like(tau_tr), tau_tr)
                        t_w = torch.where(cap, tg, t_w)
                        n_captures += int(cap.sum().item())
                        _acc("cap_tag_norm", tau_cap[cap].flatten(1).norm(dim=1))
                        _acc("cap_signal", S[cap])
                        _acc("cap_w2_norm", w2[cap].flatten(1).norm(dim=1))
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
            # frozen decoder copy for the slow term: identical value, zero slow-term grad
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
        return x_out, new_state, stats


class EngramTwoLLME3c(e3.EngramTwoLLM):
    """2L/8k plain CortexLM skeleton + EngramLayerE3c side-path before ln_f."""

    def __init__(self, cfg):
        full = dict(cfg)
        en = dict(full.get("engram") or {})
        sk = dict(full)
        sk.pop("engram", None)
        super().__init__(sk)
        self.cfg = full
        self.engram_cfg = en
        if en:
            self.engram = EngramLayerE3c(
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


# ================================================================== model build
def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in NEW_ARMS:
        raise ValueError(f"{arm} is a read-only reference; E3c builds only {NEW_ARMS}")
    cfg = m2.cfg_for_arm(PLAIN_REF, tiny=tiny, seed=seed)
    cfg["arm"] = arm
    cfg["card_e3c"] = CARD
    ens = engram_spec(tiny=tiny)
    ens.update(ARM_ENGRAM[arm])
    ens["replay_mode"] = "engram"
    cfg["engram"] = ens
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = EngramTwoLLME3c(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    if cfg.get("engram"):
        if str(cfg["engram"].get("variant", "")) in EngramLayerE3c.VARIANTS:
            model = EngramTwoLLME3c(cfg)
        else:
            model = e3.EngramTwoLLM(cfg)
    else:
        model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


def arm_layout(arm: str) -> dict:
    if ref_kind(arm) == "e3":
        return e3.arm_layout(arm)
    if ref_kind(arm) == "e3b":
        return e3b.arm_layout(arm)
    return {"d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": m2.N_HEADS, "vocab": VOCAB,
            "d_ff": int(m2.ARM_SPECS[PLAIN_REF]["d_ff"]), "n_attn": N_LAYERS,
            "n_plastic": 0, "kind": "engram", "plastic_heads": 0, "dk": EN_DK, "dv": EN_DV,
            "layout": "engram", "replace_blocks": []}


def analytic_param_breakdown(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown E3c arm {arm}")
    if ref_kind(arm) == "e3":
        b = dict(e3.analytic_param_breakdown(arm))
    elif ref_kind(arm) == "e3b":
        b = dict(e3b.analytic_param_breakdown(arm))
    else:
        # identical geometry/params to the E3 engram arms (0 new parameters)
        b = dict(e3.analytic_param_breakdown(REF_REPLAY))
        b["layout"] = "engram"
        b["variant"] = ARM_ENGRAM[arm]["variant"]
        b["capture_mode"] = ARM_ENGRAM[arm]["capture_mode"]
    return b


def flops_per_token(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown E3c arm {arm}")
    if ref_kind(arm) == "e3":
        return e3.flops_per_token(arm)
    if ref_kind(arm) == "e3b":
        return e3b.flops_per_token(arm)
    eff = efficiency_spec()
    base = e2.flops_per_token(PLAIN_REF)
    extra = eff["engram_flops_per_token_amortized"]
    out = dict(base)
    out["total"] = int(base["total"] + extra)
    out["engram"] = int(extra)
    out["variant"] = ARM_ENGRAM[arm]["variant"]
    return out


# ====================================================================== trainer
def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


_LOSS_LOCAL_T = None


def e3c_step_loss(model, x_np, gold_np, device, flags=None):
    """One optimisation step: mean CE over the 64 supervised answer tokens per step."""
    global _LOSS_LOCAL_T
    if _LOSS_LOCAL_T is None:
        _LOSS_LOCAL_T = torch.tensor(LOSS_LOCAL, dtype=torch.long)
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
    info = {"ce_task": round(float(ce.detach()), 6), "ce_total": round(float(ce.detach()), 6),
            "train_top1": round(float(acc.detach()), 5), "stats": _mean_stats(st_acc)}
    return ce, info


def train_cmd(args):
    arm = args.arm
    if arm not in NEW_ARMS:
        raise ValueError(f"{arm} is a read-only reference; E3c trains only {NEW_ARMS}")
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
             "card_e3c": CARD, "variant": ARM_ENGRAM[arm]["variant"],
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
        print(f"[p8-2l-e3c-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"],
        "variant_spec": variant_spec(arm),
        "budget": budget, "budget_spec": bspec, "config": cfg,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(),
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
    print(f"[p8-2l-e3c-train] arm={arm} variant={ARM_ENGRAM[arm]['variant']} budget={budget} "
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
            loss, info = e3c_step_loss(model, x_np, gold_np, device)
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
            print(f"[p8-2l-e3c-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"ce={info['ce_task']:.4f} acc={info['train_top1']:.4f} lr={lr:.2e} "
                  f"({rec['elapsed_s']}s)", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-e3c-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    peak_vram = None
    if device.type == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated())
    out = {
        "created_utc": _now_utc(), "card_e3c": CARD, "parent_e3_card": PARENT_E3_CARD,
        "parent_e3b_card": PARENT_E3B_CARD,
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"], "variant_spec": variant_spec(arm),
        "budget": budget, "budget_spec": bspec, "config": cfg,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(),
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
    print(f"[p8-2l-e3c-train] {arm} step={state['step']}/{state['target_steps']} "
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
        raise ValueError(f"{arm} is a read-only reference; E3c evaluates only {NEW_ARMS}")
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    if plug is not None and plug not in PLUGS:
        raise ValueError(f"plug {plug} not registered (use {PLUGS})")
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-e3c-eval] exists, skipping {out_path}", flush=True)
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
            print(f"[p8-2l-e3c-eval] {arm} [{budget}] {cond}: "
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
            print(f"[p8-2l-e3c-eval] {arm} [{budget}] {cond}: "
                  f"top1={conditions[cond]['summary']['top1_acc']:.4f} "
                  f"({conditions[cond]['elapsed_s']}s)", flush=True)
    else:
        conditions["true"] = e3._run_condition(
            model, device, "true", plug=plug, batch=int(args.batch),
            use_amp=not bool(args.no_amp))
        print(f"[p8-2l-e3c-eval] {arm}@{plug} [{budget}] true: "
              f"top1={conditions['true']['summary']['top1_acc']:.4f} "
              f"({conditions['true']['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e3c_eval_v1", "created_utc": _now_utc(), "card_e3c": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e3b_card": PARENT_E3B_CARD,
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"],
        "variant_spec": variant_spec(arm), "budget": budget, "plug": plug, "config": cfg,
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(),
        "checkpoint": _rel(ckpt_path), "checkpoint_sha256": _sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(),
        "conditions": conditions, "elapsed_s": round(time.time() - t0, 1),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e3c-eval] {arm}{'@' + plug if plug else ''} [{budget}] wrote {out_path} "
          f"({out['elapsed_s']}s)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ====================================================================== reference checks
def check_refs():
    """Verify read-only E3/E3b parents and reference evals (sha256 + expected accuracies)."""
    problems = []
    out = {"schema": "plastic_8k_2l_e3c_refs_v1", "created_utc": _now_utc(), "card_e3c": CARD,
           "e3_parent_hashes": {}, "e3b_parent_hashes": {}, "ref_evals": {}, "ok": False,
           "problems": problems}
    for rel, want in E3_EXPECTED_SHA256.items():
        got = _sha_or_none(ROOT / rel)
        out["e3_parent_hashes"][rel] = {"sha256": got, "expected": want,
                                        "match": bool(got == want)}
        if got != want:
            problems.append(f"E3 parent file hash mismatch {rel}: {got} != {want}")
    for rel, want in E3B_EXPECTED_SHA256.items():
        got = _sha_or_none(ROOT / rel)
        out["e3b_parent_hashes"][rel] = {"sha256": got, "expected": want,
                                         "match": bool(got == want)}
        if got != want:
            problems.append(f"E3b parent file hash mismatch {rel}: {got} != {want}")
    all_refs = [(FAST, "fast", arm, ref_eval_path(FAST, arm), E3_REF_EVAL_SHA256.get(f"fast/{arm}"),
                 E3_REF_EXPECTED_ACC) for arm in E3_REFS]
    all_refs += [(MID, "mid", arm, ref_eval_path(MID, arm), E3_REF_EVAL_SHA256.get(f"mid/{arm}"),
                  E3_REF_EXPECTED_ACC) for arm in E3_REFS]
    all_refs += [(FAST, "fast", arm, ref_eval_path(FAST, arm), E3B_REF_EVAL_SHA256.get(f"fast/{arm}"),
                  E3B_REF_EXPECTED_ACC) for arm in E3B_REFS]
    all_refs += [(MID, "mid", arm, ref_eval_path(MID, arm), E3B_REF_EVAL_SHA256.get(f"mid/{arm}"),
                  E3B_REF_EXPECTED_ACC) for arm in E3B_REFS]
    for _budget, bname, arm, p, want, accmap in all_refs:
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
    (ART / "refs_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    if not out["ok"]:
        for pr in out["problems"]:
            print(f"[p8-2l-e3c-refs] FAIL {pr}", flush=True)
        raise RuntimeError(f"E3c reference check failed: {out['problems'][:3]}")
    print(f"[p8-2l-e3c-refs] ok: {len(out['ref_evals'])} reference evals verified "
          f"(E3 + E3b, sha256 + expected accuracies), parents unchanged", flush=True)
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
    """Exact gradient-path audit for one E3c arm (tiny model, CPU).

    Passes:
      (1) slow-term only (flags {"fast":"off"}): CE enters through the isolated slow readout.
          Every engram parameter must have EXACTLY zero gradient (slow term reaches no param).
      (2) same with the readout cut from the graph ({"fast":"off","out_detach":True}):
          identical logits/CE and identical gradients on every tensor -> the slow readout
          contributes zero parameter gradient.
      (3) fast-term only ({"slow":"off"}): fast-branch engram parameters receive gradient,
          slow_scale receives none.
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
    # fast-term only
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
    """Capture must leave the fast bank keys/vals/occ/util bitwise unchanged.

    Runs one dev episode through chunk 0 + chunk 1 at identical init weights for `arm` and the
    capture-off control, and records the bank tensors before/after the capture step. Also
    records that the captured slow state (w2) is built without autograd history.
    """
    p8.seed_all(SEED)
    model, _cfg = build_model(arm, tiny=True, seed=SEED)
    model.eval()
    if getattr(model.engram, "variant", None) != ARM_ENGRAM[arm]["variant"]:
        raise RuntimeError("variant mismatch")
    rec = {"arm": arm, "variant": ARM_ENGRAM[arm]["variant"],
           "capture_mode": ARM_ENGRAM[arm]["capture_mode"]}
    # hook the boundary capture: wrap forward of the layer by comparing input/output state
    calls = []
    orig_forward = model.engram.forward

    def wrapped(x, ids, state=None, flags=None):
        x_out, new_state, stats = orig_forward(x, ids, state=state, flags=flags)
        calls.append({"had_state": state is not None,
                      "state_before": None if state is None else state,
                      "state_after": new_state, "stats": stats})
        return x_out, new_state, stats

    model.engram.forward = wrapped
    ep = e3.make_episode("dev", 0, "true")
    xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
    with torch.no_grad():
        model.forward_chunk(xs[:, :CTX], state=None)
        model.forward_chunk(xs[:, CTX:], state={"engram": calls[0]["state_after"]})
    st0 = calls[0]["state_after"]
    st1 = calls[1]["state_after"]
    rec["chunk0_pending"] = bool(st0["pending"].any())
    rec["chunk1_pending"] = bool(st1["pending"].any())
    rec["n_writes_chunk0"] = int(st0["n_writes"])
    rec["n_captures"] = int(st1["n_captures"])
    for k in ("keys", "vals", "occ", "util"):
        rec[f"bank_{k}_unchanged_by_capture"] = bool(torch.equal(st0[k], st1[k]))
    rec["bank_untouched"] = bool(all(rec[f"bank_{k}_unchanged_by_capture"]
                                     for k in ("keys", "vals", "occ", "util")))
    rec["w2_chunk0_norm"] = float(st0["w2"].norm())
    rec["w2_chunk1_norm"] = float(st1["w2"].norm())
    rec["w2_changed_by_capture"] = bool(not torch.equal(st0["w2"], st1["w2"]))
    rec["w2_requires_grad"] = bool(st1["w2"].requires_grad)
    rec["tag_requires_grad"] = bool(st1["tau"].requires_grad)
    rec["e_requires_grad"] = bool(st1["e"].requires_grad)
    mode = ARM_ENGRAM[arm]["capture_mode"]
    if mode == "boundary":
        rec["expect_capture"] = True
        rec["pass"] = bool(rec["bank_untouched"] and rec["chunk0_pending"] and
                           rec["n_captures"] == 1 and rec["w2_changed_by_capture"] and
                           rec["w2_chunk1_norm"] > 0.0 and not rec["w2_requires_grad"] and
                           not rec["tag_requires_grad"])
    elif mode == "novelty":
        rec["expect_capture"] = True
        rec["pass"] = bool(rec["bank_untouched"] and rec["n_captures"] >= 1 and
                           rec["w2_chunk1_norm"] > 0.0 and not rec["w2_requires_grad"] and
                           not rec["tag_requires_grad"])
    else:
        rec["expect_capture"] = False
        rec["pass"] = bool(rec["bank_untouched"] and rec["n_captures"] == 0 and
                           rec["w2_chunk0_norm"] == 0.0 and rec["w2_chunk1_norm"] == 0.0 and
                           not rec["w2_changed_by_capture"])
    # also verify bank tensors equal the capture-off control exactly at identical init
    p8.seed_all(SEED)
    m_off, _ = build_model("e3c-capture-off", tiny=True, seed=SEED)
    m_off.eval()
    with torch.no_grad():
        _l, _h, s0, _ = m_off.forward_chunk(xs[:, :CTX], state=None)
        _l, _h, s1, _ = m_off.forward_chunk(xs[:, CTX:], state=s0)
    rec["bank_bitwise_equal_to_capture_off"] = bool(
        all(torch.equal(st1[k], s1["engram"][k]) for k in ("keys", "vals", "occ", "util")))
    rec["pass"] = bool(rec["pass"] and rec["bank_bitwise_equal_to_capture_off"])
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
    w2 = w2 * 0.0 if ARM_ENGRAM[arm]["capture_mode"] == "off" else w2
    r_ref = torch.randn(4, dv)
    r_slow, raw = eng.slow_readout(q, gate, w2, r_ref=r_ref, flags=None)
    out = {"arm": arm, "r_slow_requires_grad": bool(r_slow.requires_grad),
           "r_slow_raw_requires_grad": bool(raw.requires_grad),
           "r_slow_norm": float(r_slow.detach().norm())}
    # grads cannot flow back into inputs
    if r_slow.requires_grad:
        r_slow.sum().backward()
        out["q_grad_none"] = bool(q.grad is None)
        out["gate_grad_none"] = bool(gate.grad is None)
        out["w2_grad_none"] = bool(w2.grad is None)
    else:
        out["q_grad_none"] = True
        out["gate_grad_none"] = True
        out["w2_grad_none"] = True
    out["pass"] = bool(out["r_slow_requires_grad"] is False and out["q_grad_none"] and
                       out["gate_grad_none"] and out["w2_grad_none"])
    if ARM_ENGRAM[arm]["capture_mode"] == "off":
        out["zero_w2_gives_zero_readout"] = bool(float(r_slow.detach().abs().max()) == 0.0)
        out["pass"] = bool(out["pass"] and out["zero_w2_gives_zero_readout"])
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
        print(f"[p8-2l-e3c-gradprobe] {arm}: slow_engram_nonzero="
              f"{res[arm]['slow_term_engram_nonzero']} coupled="
              f"{res[arm]['slow_term_coupled_tensors']} pass={res[arm]['pass']} "
              f"bank_inv={res[arm]['capture_bank_invariance']['pass']} "
              f"readout_detach={res[arm]['slow_readout_detach']['pass']}", flush=True)
    out = {"schema": "plastic_8k_2l_e3c_gradprobe_v1", "created_utc": _now_utc(),
           "card_e3c": CARD, "arms": res,
           "all_pass": all(r["pass_all"] for r in res.values())}
    GRADPROBE_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e3c-gradprobe] all_pass={out['all_pass']} wrote {GRADPROBE_PATH}", flush=True)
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
    out = {
        "schema": "plastic_8k_2l_e3c_audit_v1", "created_utc": _now_utc(), "card_e3c": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e3b_card": PARENT_E3B_CARD,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "capture_spec": capture_spec(),
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "layout_checks": {
            "write_end_index": e3.WRITE_END, "cue_start_index": e3.CUE_START,
            "gap_distance_tokens": e3.GAP_DISTANCE, "filler_gap_tokens": e3.FILLER_GAP_TOKENS,
            "write_phase_in_chunk0": bool(e3.WRITE_END < CTX),
            "cue_phase_in_chunk1": bool(e3.CUE_START >= CTX),
            "loss_local_positions": LOSS_LOCAL,
            "symbol_ids_disjoint_and_in_vocab": True,
            "identical_to_e3": True,
            "boundary_pos": BOUNDARY_POS,
            "write_positions": WRITE_POSITIONS,
            "write_to_boundary_lags": BOUNDARY_LAGS,
            "boundary_tag_decay": [round(math.exp(-l / CS_WINDOW), 4) for l in BOUNDARY_LAGS],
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
        bad.append(f"reference/parent check failed: {refs['problems'][:2]}")
    for arm, gp in grad_arms.items():
        if not gp["pass_all"]:
            bad.append(f"gradient-path/capture audit failed for {arm}")
    if not init_eq["all_equal"]:
        bad.append("init equality vs E3 engram arm failed")
    AUDIT_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    if bad:
        raise RuntimeError(f"E3c audit failed: {bad}")
    print(f"[p8-2l-e3c-audit] ok overlap={overlap} gap={e3.GAP_DISTANCE} "
          f"frozen_v1={out['frozen_assets']['frozen_v1_unchanged']} refs_ok={refs['ok']} "
          f"grad_all_pass={all(g['pass_all'] for g in grad_arms.values())} "
          f"init_equal={init_eq['all_equal']} wrote {AUDIT_PATH}", flush=True)
    return out


def probe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    out = e3.compute_probe()
    out["card_e3c"] = CARD
    PROBE_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e3c-probe] chunk1_value_tokens={out['chunk1_value_tokens']} "
          f"marginal_top1={out['marginal_predictor_top1_acc']} "
          f"cue_lookup={out['cue_lookup_top1_acc_half_split']} "
          f"markov={out['chunk1_markov_order2_top1_acc']} chance={CHANCE_TOP1} wrote {PROBE_PATH}",
          flush=True)
    return out


# ============================================================== snapshot isolation
def snapshot_mid_cmd(args=None):
    MID_DIR.mkdir(parents=True, exist_ok=True)
    man_path = MID_DIR / "snapshot_manifest.json"
    code_path = MID_DIR / "code_snapshot_plastic_8k_2l_e3c.py"
    force = bool(getattr(args, "force", False))
    cur_sha = _sha_or_none(Path(__file__))
    if man_path.exists() and not force:
        man = _read_json(man_path)
        if man.get("module_sha256") == cur_sha:
            print(f"[p8-2l-e3c-snap] exists and matches current module ({cur_sha[:12]})", flush=True)
            return man
        raise RuntimeError("mid snapshot exists but module changed; rerun with --force")
    man = {
        "schema": "plastic_8k_2l_e3c_mid_snapshot_v1", "created_utc": _now_utc(),
        "card_e3c": CARD, "parent_e3_card": PARENT_E3_CARD, "parent_e3b_card": PARENT_E3B_CARD,
        "label": EVIDENCE_LABEL[MID], "budget_spec": budget_spec(MID),
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "capture_spec": capture_spec(),
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "note": ("exploratory mid run (4,883 steps = 20,000,768 tokens), NOT pre-registered; "
                 "isolated snapshot: code/protocol/config hashed and code copied before "
                 "training; pre-registered fast protocol/constants unchanged. Reference arms "
                 "are read-only E3/E3b artifacts."),
        "arms_trained": list(NEW_ARMS), "arms_reference_read_only": list(E3_REFS + E3B_REFS),
        "module_sha256": cur_sha,
        "protocol_sha256": _sha_or_none(ROOT / PROTOCOL),
        "config_sha256": _sha_or_none(CONFIG_MIRROR),
        "parent_plastic_8k_sha256": _sha_or_none(ROOT / "plastic_8k.py"),
        "parent_plastic_8k_2l_sha256": _sha_or_none(ROOT / "plastic_8k_2l.py"),
        "parent_plastic_8k_2l_e2_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e2.py"),
        "parent_plastic_8k_2l_e2c_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e2c.py"),
        "parent_plastic_8k_2l_e3_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e3.py"),
        "parent_plastic_8k_2l_e3b_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e3b.py"),
        "stats_conventions_sha256": _sha_or_none(ROOT / "stats_conventions.py"),
        "e3_ref_eval_sha256": E3_REF_EVAL_SHA256,
        "e3b_ref_eval_sha256": E3B_REF_EVAL_SHA256,
        "code_snapshot": code_path.name,
    }
    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    code_path.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[p8-2l-e3c-snap] wrote {man_path} + {code_path.name} (module {cur_sha[:12]})",
          flush=True)
    return man


def check_mid_snapshot():
    man_path = MID_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError("mid snapshot missing; run `plastic_8k_2l_e3c.py snapshot-mid` first")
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
    """Paired non-inferiority test of (a - b) > margin_pp.

    Reports the standard paired test (exact McNemar + both 95% CIs) and a one-sided paired
    episode-cluster bootstrap non-inferiority p-value: fraction of cluster-bootstrap
    differences at or below the margin (with +1 smoothing, RNG seed+1).
    """
    rows_a = _rows_for(eva, cond, "top1")
    rows_b = _rows_for(evb, cond, "top1")
    pt = _pair_test(eva, evb, cond, "top1")
    ma = {str(r["id"]): r for r in rows_a}
    mb = {str(r["id"]): r for r in rows_b}
    ids = sorted(i for i in ma if i in mb)
    a = np.array([float(ma[i]["correct"]) for i in ids])
    b = np.array([float(mb[i]["correct"]) for i in ids])
    cl = np.array([str(ma[i]["book"]) for i in ids])
    d = a - b
    uniq, inv = np.unique(cl, return_inverse=True)
    G = len(uniq)
    sums = np.bincount(inv, weights=d, minlength=G)
    cnts = np.bincount(inv, minlength=G).astype(np.float64)
    rng = np.random.default_rng(int(seed) + 1)
    pick = rng.integers(0, G, size=(int(n_boot), G))
    cl_pool_pp = 100.0 * sums[pick].sum(axis=1) / np.maximum(cnts[pick].sum(axis=1), 1.0)
    p_ni = (1 + int((cl_pool_pp <= margin_pp).sum())) / float(int(n_boot) + 1)
    task_idx = np.random.default_rng(int(seed) + 2).integers(0, len(d), size=(int(n_boot), len(d)))
    task_pp = 100.0 * d[task_idx].mean(axis=1)
    p_ni_task = (1 + int((task_pp <= margin_pp).sum())) / float(int(n_boot) + 1)
    pt = dict(pt)
    pt["kind"] = "non_inferiority"
    pt["margin_pp"] = float(margin_pp)
    pt["ni_cluster_bootstrap_p"] = round(float(p_ni), 6)
    pt["ni_task_bootstrap_p"] = round(float(p_ni_task), 6)
    pt["ni_ci_lower_gt_margin"] = bool(pt["cluster_bootstrap_pooled_ci_pp"][0] > margin_pp)
    pt["ni_task_ci_lower_gt_margin"] = bool(pt["task_bootstrap_ci_pp"][0] > margin_pp)
    return pt


def primary_family(evs, arm=PRIMARY):
    """Holm m=2 family for one candidate arm: E-A (true vs E3b detach, non-inferiority margin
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


def learnability_gate(evals, trains, arms=None):
    """Pre-registered fast learnability gate (same rule as E3/E3b), over the new arms."""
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


def arm_reading(recs, gate_passed, retention_ok, arm=PRIMARY):
    if not gate_passed:
        return "TASK_NOT_LEARNED_AT_MID"
    a = recs.get(f"{arm}_vs_{REF_DETACH}__true", {})
    b = recs.get(f"{arm}_vs_{REF_MATCHED}__slow_only", {})
    ea = bool(a.get("cleared_non_inferior"))
    eb_formal = bool(b.get("cleared_gain"))
    eb_info = bool(b.get("informative_gain"))
    if ea and eb_info:
        return "CAPTURE_SEPARATION_SUPPORTED" if retention_ok \
            else "BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY"
    if ea and eb_formal:
        return "CAPTURE_CONSOLIDATION_AT_FLOOR"
    if ea:
        return "CAPTURE_CONSOLIDATION_LOST"
    return "FAST_DELIVERY_LOST"


def retention_guard(evals, arm=PRIMARY):
    """Pre-registered retention / selectivity guards (same rule as E3/E3b, per arm)."""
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
    g_sel = bool(a_no_write <= GATE_SELECTIVITY_MAX and a_mask <= GATE_SELECTIVITY_MAX)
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


def control_ablation_check(evals, arms=None):
    """e3c-capture-off ablation: slow_only must be at chance (<= 25% floor) and true ~ fast."""
    arms = arms or CONTROL_ARMS
    out = {}
    for arm in arms:
        if arm not in evals:
            out[arm] = {"ok": False, "reason": "missing"}
            continue
        c = evals[arm]["conditions"]
        slow = c["slow_only"]["summary"]["top1_acc"]
        true = c["true"]["summary"]["top1_acc"]
        fast = c["fast_only"]["summary"]["top1_acc"] if "fast_only" in c else None
        ok = bool(slow <= INFORMATIVE_FLOOR and (fast is None or abs(true - fast) <= 0.02))
        out[arm] = {"slow_only_top1": slow, "true_top1": true, "fast_only_top1": fast,
                    "slow_only_at_or_below_floor_25": bool(slow <= INFORMATIVE_FLOOR),
                    "true_equals_fast_only_within_2pp": bool(
                        fast is None or abs(true - fast) <= 0.02), "ok": ok}
    return out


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
        raise RuntimeError(f"E3c reference check failed: {refs['problems'][:3]}")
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
        "schema": "plastic_8k_2l_e3c_results_v1", "created_utc": _now_utc(), "card_e3c": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e3b_card": PARENT_E3B_CARD,
        "budget": budget, "budget_spec": bspec, "seed": SEED,
        "pre_registered": bool(budget == FAST), "single_seed": True,
        "evidence_label": EVIDENCE_LABEL[budget], "protocol": PROTOCOL,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "capture_spec": capture_spec(),
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "efficiency_spec": efficiency_spec(), "arms_in_summary": arms,
        "eval_sources": ev_src, "ref_check": {
            "ok": refs["ok"],
            "ref_evals": {k: {"sha256": v["sha256"], "match": v["match"]}
                          for k, v in refs["ref_evals"].items()},
            "e3_parent_hashes": refs["e3_parent_hashes"],
            "e3b_parent_hashes": refs["e3b_parent_hashes"]},
        "arms": {},
    }
    for arm in arms:
        ev, tr = evs[arm], trains.get(arm)
        if ref_kind(arm) != "new":
            desc = dict(REF_DESC[arm])
        else:
            desc = {"status": "NEW_E3C_ARM", "layout": "engram", "kind": "engram",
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

    prim = primary_family(evs, PRIMARY)
    sec_fams = {a: primary_family(evs, a) for a in SECONDARY_ARMS + CONTROL_ARMS}
    gate = learnability_gate(evs, trains)
    rets = {a: retention_guard(evs, a) for a in NEW_ARMS}
    ctrl = control_ablation_check(evs)
    res["primary_family"] = {
        "arm": PRIMARY,
        "endpoint": ("co-primary (Holm m=2): E-A held-out dev `true` non-inferior to read-only "
                     f"E3b mid {REF_DETACH} (margin {NI_MARGIN_PP:+.1f} pp; one-sided paired "
                     "cluster-bootstrap p); E-B `slow_only` > matched-extra-token "
                     f"{REF_MATCHED} with winner >= 25% floor. 4,096 queries / 512 episodes, "
                     "chance 12.5%."),
        "holm_m": HOLM_M, "comparisons": prim,
    }
    res["secondary_families"] = {
        a: {"arm": a, "holm_m": HOLM_M, "comparisons": sec_fams[a],
            "note": ("SECONDARY/EXPLORATORY mechanism arm (not the confirmatory family)"
                     if a in SECONDARY_ARMS else
                     "CONTROL ablation arm (capture transfer ablated; slow_only expected at "
                     "chance; families reported descriptively)")}
        for a in SECONDARY_ARMS + CONTROL_ARMS}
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
        for b in (PLAIN_REF, DENSE_REF, REF_REPLAY, REF_MATCHED, REF_DETACH):
            _sec(arm, b, "true")
            if b in (REF_MATCHED, REF_DETACH):
                _sec(arm, b, "slow_only")
                _sec(arm, b, "fast_only")
            if b == REF_REPLAY:
                _sec(arm, b, "slow_only")
            for c in ("noisy_key", "mask_key", "shuffled_memory", "no_write"):
                _sec(arm, b, c)
    _sec(PRIMARY, "e3c-capture-off", "slow_only")
    _sec("e3c-capture-learned", PRIMARY, "slow_only")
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
    if budget == FAST:
        reading = classify_fast_reading(gate_passed)
        detail = {"primary": "not read at fast (fast is a 1.23M-token smoke; endpoints are "
                             "defined on the exploratory mid run)",
                  "secondary": {a: "not read at fast" for a in SECONDARY_ARMS + CONTROL_ARMS}}
    else:
        core_primary = arm_reading(prim, gate_passed, rets[PRIMARY]["healthy"], PRIMARY)
        sec_readings = {
            a: f"SECONDARY_{a}_{arm_reading(sec_fams[a], gate_passed, rets[a]['healthy'], a)}"
            for a in SECONDARY_ARMS}
        sec_readings.update({
            a: f"CONTROL_{a}_{arm_reading(sec_fams[a], gate_passed, rets[a]['healthy'], a)}"
            for a in CONTROL_ARMS})
        if not gate_passed:
            reading = "TASK_NOT_LEARNED_AT_MID"
        elif core_primary == "CAPTURE_SEPARATION_SUPPORTED":
            reading = core_primary
        else:
            hit = [a for a, rd in sec_readings.items()
                   if rd.endswith("_CAPTURE_SEPARATION_SUPPORTED") and a in SECONDARY_ARMS]
            reading = ("SECONDARY_ARM_CLEARS_BOTH_NEEDS_REPLICATION" if hit else core_primary)
        detail = {"primary_core": core_primary, "secondary": sec_readings,
                  "control_ablation_ok": all(v.get("ok") for v in ctrl.values())}
    res["verdict"] = {
        "budget_verdict": EVIDENCE_LABEL[budget],
        "fast_gate_passed": gate_passed,
        "fast_verdict": classify_fast_reading(gate_passed),
        "reading": reading,
        "detail": detail,
        "policy": ("E-A cleared iff diff_pp >= -2.0 AND 95% cluster AND task bootstrap CIs "
                   "have lower bound > -2.0 pp AND one-sided paired cluster-bootstrap "
                   "non-inferiority p < .05 after Holm (m=2). E-B cleared iff diff>0 AND both "
                   "CIs exclude 0 AND exact two-sided McNemar Holm p<.05 AND winner >= 25% "
                   "(2x chance informative floor). Fast is a 1.23M-token smoke (NOT semantic "
                   "evidence); if the fast learnability gate fails, no mid is run -> "
                   "TASK_NOT_LEARNED_AT_FAST."),
    }
    res["_jsonable_marker"] = True
    res = _jsonable(res)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = _render_md(res, evs)
    out_md.write_text(md, encoding="utf-8")
    print(f"[p8-2l-e3c-summarize] {budget}: reading={reading} gate={gate_passed} "
          f"wrote {out_json.name} + {out_md.name}", flush=True)
    return res


def _render_md(res, evs):
    L = []
    A = L.append
    b = res["budget"]
    A(f"# E3c capture-gated engram consolidation — budget `{b}` (card {CARD})")
    A("")
    A(f"_created {res['created_utc']} - single seed 20261224 - 2L/8k skeleton - "
      f"local only (fast); E3/E3b refs read-only_")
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
    ca = res.get("control_ablation", {})
    if ca:
        A(f"- capture-off control ablation: {json.dumps(ca)}")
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
    A("- E3c uses NO inner replay and NO gradient replay of engram entries: consolidation is "
      "the local E4 tag->capture transfer `w2 <- w2*exp(-dt/tau_slow) + eta_capture*S_t*tau_now` "
      "over the fixed rank-16 basis W1 (0 new parameters; `_replay` inherited from E3 is never "
      "called).")
    A("- The slow readout is isolated and amplitude-calibrated: "
      "`r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
      "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())`.")
    A("- E3 reference arms (`2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched`) and "
      "E3b reference arms (`e3b-replay-detach`, `e3b-replay-frozen-fast`, `e3b-replay-signal`) "
      "are read-only artifacts (sha256-verified).")
    A("")
    A("## Task and mechanism")
    A("")
    tb = res["taskbed_spec"]
    en = res["engram_spec"]
    cs = res["capture_spec"]
    A(f"- synthetic associative recall identical to E3: {tb['n_pairs']} key->value pairs "
      f"written in chunk 0 (single-token keys from {tb['key_symbols']} symbols, values uniform "
      f"from {tb['value_symbols']} symbols, fresh mapping per episode); {tb['q_per_ep']} "
      f"queries in chunk 1 after a {tb['gap_distance']}-token cross-boundary memory gap; "
      f"chance top-1 = {tb['chance_top1']}.")
    A(f"- fast engram bank (unchanged E3): {en['n_slots']} slots, sparse key d_k={en['dk']} "
      f"top-k={en['kwta']} (support fraction {en['kwta'] / en['dk']:.4f}), value d_v={en['dv']}, "
      f"top-{en['topk_read']} read, K={en['cleanup_k']} cleanup readout, content-feature gate; "
      f"novelty alloc rule tau={en['tau_alloc']}.")
    A(f"- capture cascade in the rank-{en['slow_rank']} slow basis (E4 rule): tau_e={cs['tau_e']}, "
      f"window W={cs['window']} tokens, tau_slow={cs['tau_slow']}, induction kappa="
      f"{cs['ind_kappa']}, theta={cs['ind_theta']}, eta_e={cs['eta_e']}, eta_capture="
      f"{cs['eta_capture']}; boundary capture pos {cs['boundary_pos']} with write->boundary lags "
      f"{cs['write_to_boundary_lags']} and tag decay {cs['boundary_tag_decay']}.")
    A(f"- capture-learned uses the endogenous write-novelty threshold "
      f"S_t = 1[write_novelty_t >= {cs['nov_threshold']}]; capture-off sets S_t = 0.")
    A(f"- matched-extra-token control (E3 ref): identical layer/params/capacity and replay "
      f"steps, but replay targets a FIXED random key->value mapping (slow_only {100 * 0.125977:.2f}% "
      f"at mid).")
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
    A(f"- efficiency accounting: added params {eff['engram_added_params']} (all E3c variants +0 "
      f"vs E3/E3b) vs dense parent plastic {eff['dense_parent_added_params']} "
      f"(x{eff['dense_parent_added_params'] / max(eff['engram_added_params'], 1):.2f} fewer); "
      f"added FLOPs/token {eff['engram_flops_per_token_amortized']} "
      f"({eff['engram_flops_breakdown_per_token']}) vs E3 engram "
      f"{eff['e3_engram_added_flops_per_token']} and dense parent plastic "
      f"{eff['dense_parent_plastic_flops_per_token']} (ratio "
      f"{eff['engram_added_flops_ratio_vs_dense_plastic']}); total FLOPs/token "
      f"{eff['engram_total_flops_per_token']} vs dense parent "
      f"{eff['dense_parent_total_flops_per_token']}.")
    A(f"- state: fast bank capacity {eff['engram_fast_bank_state_floats_capacity']} floats "
      f"(active 8 slots {eff['engram_fast_bank_state_floats_active_8slots']}), slow consolidated "
      f"state {eff['engram_slow_state_floats_per_episode']} floats + cascade trace "
      f"{eff['engram_cascade_state_floats_per_episode']} floats per episode, fixed basis "
      f"{eff['engram_fixed_basis_floats']} floats; dense parent fast state "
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
            f"{100 * rec['conditions'][c]['top1_acc']:.2f}%"
            if c in rec["conditions"] and rec["conditions"][c].get("top1_acc") is not None
            else "-" for c in conds) + " |")
    A("")
    A("## Key-separation / capture diagnostics (dev `true` pass; new arms + E3/E3b engam refs)")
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
          f"bootstrap p Holm<.05; E-B: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= 25%)")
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
              f"{_fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | "
              f"{_fmt_ci(r['task_bootstrap_ci_pp'])} | {r['mcnemar_exact_p']:.6g} | "
              f"{p_h:.6g} | {r['holm_adjusted_p']:.6g} | **{cleared}** | "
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
          f"{r['diff_pp']:+.2f} | {_fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | "
          f"{r['mcnemar_exact_p']:.6g} | {r['direction']} |")
    A("")
    A("## Notes")
    A("")
    A("- `slow_only` (engram arms) is the pre-registered slow-only consolidation plug: fast "
      "readout off, slow readout on. `slow_only_matched` is the E3/E3b post-hoc diagnostic "
      "carried over (slow direction rescaled to the fast readout amplitude; for E3c arms the "
      "default readout already uses unit amplitude, so the two nearly coincide).")
    A("- `e3c-capture-off` is the pre-registered ablation control: identical bank, cascade and "
      "readout plumbing with the transfer ablated (w2 stays zero).")
    A("- All E3c constants (three variants with exact capture rules and frozen/detached tensors, "
      "taskbed, engram geometry, arms, budgets, co-primary endpoints with the -2 pp "
      "non-inferiority margin, Holm m=2 families, learnability gate, verdict rules) were fixed "
      "in `plastic_8k_2l_e3c.py` + `configs/plastic_8k_2l_e3c.json` + "
      "`plastic_8k_2l_e3c_protocol.md` before any fast or exploratory-mid training.")
    A("- E3/E3b reference arms and their eval JSONs are read-only (sha256 verified in "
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
                loss, info = e3c_step_loss(model, x_np, gold_np, device)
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
        print(f"[p8-2l-e3c-smoke] {arm}: step_s={rec['step_seconds']} peak_mib={peak} "
              f"losses={[round(v, 3) for v in losses]}", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args=None):
    """Tiny CPU sanity per new arm: loss decrease, bank write/retrieval, capture, readout."""
    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    x_np, gold_np, eps = e3.build_train_batch(0)
    out = {"schema": "plastic_8k_2l_e3c_sanity_v1", "created_utc": _now_utc(),
           "card_e3c": CARD, "arms": {}}
    for arm in NEW_ARMS:
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2))
        losses = []
        gn = {}
        for s in range(12):
            opt.zero_grad(set_to_none=True)
            loss, info = e3c_step_loss(model, x_np, gold_np, device)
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
            "n_captures": int(est1.get("n_captures", -1)),
            "cap_tag_norm": round(float(est1.get("cap_tag_norm", float("nan"))), 5),
            "cap_decay": round(float(est1.get("cap_decay", float("nan"))), 5),
            "slow_w2_norm": round(float(engr["w2"].norm()), 5),
            "slow_readout_cos_to_stored_values": round(float(coslv.mean()), 5),
            "read_gate_true_cue": round(float(est1.get("read_gate", float("nan"))), 5),
            "read_s_max_true_cue": round(float(est1.get("read_s_max", float("nan"))), 5),
            "slow_r_norm_true_cue": round(float(est1.get("slow_r_norm", float("nan"))), 5),
            "first_step_stats": info["stats"],
        }
        out["arms"][arm] = rec
        print(f"[p8-2l-e3c-sanity] {arm}: losses {rec['loss_first']} -> {rec['loss_last']} "
              f"writes={rec['bank_writes']} captures={rec['n_captures']} slow_cos="
              f"{rec['slow_readout_cos_to_stored_values']} w2norm={rec['slow_w2_norm']} "
              f"keycos={rec['write_key_pair_cos']}", flush=True)
        del model
    SANITY_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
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
                      "capture_spec": capture_spec()}, indent=1))
    return rows


def main():
    ap = argparse.ArgumentParser(description="E3c capture-gated engram consolidation")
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
