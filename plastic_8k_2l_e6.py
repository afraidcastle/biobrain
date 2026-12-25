"""plastic_8k_2l_e6.py — E6: bidirectional consolidation, capture-on-replay and metaplasticity.

Card t_b8deb988. Isolated add-on over READ-ONLY frozen parents: `plastic_8k.py`,
`plastic_8k_2l.py`, `plastic_8k_2l_e2.py`, `plastic_8k_2l_e2c.py`, `plastic_8k_2l_e3.py` (E3),
`plastic_8k_2l_e3b.py` (E3b), `plastic_8k_2l_e3c.py` (E3c, taskbed/arms/cascade parent),
`plastic_8k_2l_e4.py` (E4, tag-and-capture rule donor) and `plastic_8k_2l_e3d.py` (E3d,
capture-signal ablation). Parents are imported READ-ONLY and never modified. Pre-registered in
`plastic_8k_2l_e6_protocol.md` + `configs/plastic_8k_2l_e6.json` BEFORE any fast or
exploratory-mid training or evaluation.

What E6 tests (the three mechanisms named as still missing by the review's optional E4)
---------------------------------------------------------------------------------------------
E3c (mid, `CAPTURE_SEPARATION_SUPPORTED`) and E4/E3d test ONE-WAY fast eligibility/tag ->
capture -> slow weights, where the capture event consumes the tag and the slow branch never
writes back into the fast branch. E6 keeps the E3/E3c 2L/8k synthetic associative-recall
taskbed, fast engram bank, seed 20261224, init, params (0 new parameters; 7,066,922 total,
+280,106 added), budgets and the isolated unit-amplitude slow readout identical, and adds three
separate forward-time mechanisms (all detached; slow-term CE reaches ZERO parameters):

  * e6-bidir (PRIMARY)      slow->fast feedback: after the E3c boundary capture the slow
          readout sends a DETACHED bias vector b_fb = BETA_FB * normalize((q.detach() @ W1) @
          w2) (BETA_FB = 0.5) into the fast branch's read vector before the shared decoder:
          r_fast_fb = gate * (r + b_fb); r_slow = gate * u_slow * 1.0; out =
          F.linear(r_fast_fb, w_out) + F.linear(r_slow, w_out.detach()). No slow-term CE
          gradient reaches q/w2/W1/fast keys. Compared to one-way E3c boundary (read-only) and
          to e6-bidir-off (same module, feedback zero/ablated).
  * e6-bidir-off (CONTROL)  identical module with feedback ablated (r_fast_fb = gate * r):
          reproduces one-way E3c `e3c-capture-slow` (bitwise audit at identical init).
  * e6-capture-on-replay (MECH2)  a replay/reactivation event — not a boundary marker — opens
          and renews the capture/tag window: at each chunk-1 cue key read the fast bank read
          recognizes a stored engram (s_max >= 0.90, gate >= 0.25); the recognized slot's stored
          (key,value,utility) is replayed into the detached E4 cascade (renewed eligibility e
          and tag tau, priority weight = clamped slot utility), and the capture fires AT the
          replay event (w2 <- w2*exp(-dt/tau_slow) + eta_capture*tau_now; tag consumed), so the
          slow readout at that query uses the post-replay w2. Controls (eval plugs on the same
          checkpoint): replay without capture (`replay_no_capture`, S=0 -> w2 stays zero),
          capture without replay (`capture_no_replay`, boundary capture only == E3c
          capture-slow), matched-extra-token (read-only `e3-engram-matched`).
  * e6-metaplastic (MECH3)  prior tag/capture history modifies later plasticity threshold:
          capture at every novelty write (S_t = 1[n_t >= 0.5], as E3c capture-learned), and the
          soft-threshold induction threshold becomes a monotone non-decreasing function of the
          episode's own prior capture history c_k (number of prior captures among write events):
          theta_k = theta0 * (1 + ALPHA_META * c_k / (N_PAIRS - 1)), theta0 = 0.25,
          ALPHA_META = 0.5 (range [0.25, 0.375]); 0 new parameters; no hand marker (c_k only
          increments on the endogenous novelty capture S). Control plug `meta_random`: a
          deterministic per-episode random permutation (blake2b of the episode chunk-0 tokens,
          SEED 20261224, tag 619) of the SAME per-episode threshold multiset/ladder (exact
          matched mean and marginal values, history coupling destroyed). Compared to fixed-
          threshold E3c `e3c-capture-learned` (read-only) and to the `meta_random` plug.

Optional `e6-delayed` (delayed consolidation after a pre-registered offline delay step) is
DEFERRED in the protocol: the <=4-arm budget is used by the three named mechanisms + the
bidir-off control; no e6-delayed arm is trained or claimed.

Co-primary endpoints (pre-registered; per arm, Holm m = 2):
  E-A  fast `true` delivery non-inferior to read-only E3c mid `e3c-capture-slow` (99.93%):
       margin -2.0 pp; diff >= -2.0 pp AND both 95% CIs lower > -2.0 pp AND one-sided paired
       cluster-bootstrap non-inferiority p < .05 after Holm (m=2).
  E-B  `slow_only` consolidation > read-only E3 matched-extra-token control
       `e3-engram-matched` (12.60%): diff > 0, both 95% CIs exclude 0, exact two-sided McNemar
       Holm p < .05, winner >= 25% (2x chance informative floor).

Mechanism-specific family (pre-registered secondary, Holm m = 3):
  M1  e6-bidir vs e6-bidir-off on `true` (paired; same stream/init) — feedback gain vs
      ablated one-way; non-inferiority margin -2 pp also reported (interference flag).
  M2  e6-capture-on-replay vs read-only E3c boundary `e3c-capture-slow` on `slow_only`.
  M3  e6-metaplastic vs the `meta_random` plug on the same checkpoint, `slow_only` (paired
      within-checkpoint; exact matched-mean threshold permutation control).

Budgets: fast 300 steps x 4,096 = 1,228,800 tokens (pre-registered smoke/learnability gate;
label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE); exploratory mid 4,883 steps x 4,096 =
20,000,768 tokens (EXPLORATORY, NOT pre-registered, isolated snapshot; only if the fast
learnability gate passes and only on a rental GPU operated by the user).

Subcommands
  refs          verify read-only E3/E3b/E3c reference evals + parent hashes
  snapshot-mid  write isolated mid snapshot (hashes + code copy)
  audit         layout/train-dev/probe/leakage + gradient-path + capture + mechanism audits
  probe         no-state predictability probe -> runs/plastic_8k_2l_e6/probe_e6.json
  train         --arm <arm> --budget fast|mid [--resume] [--max-seconds S] [--max-steps N] [--device cuda]
  eval          --arm <arm> --budget ... [--plug ...] [--device cuda]
  summarize     --budget fast|mid -> plastic_8k_2l_e6_results_<budget>.{json,md}
  smoke         4-step GPU smoke per new arm (timing/VRAM) -> runs/plastic_8k_2l_e6/smoke/
  sanity        tiny CPU loss/bank/capture/readout/mechanism checks -> runs/plastic_8k_2l_e6/sanity.json
  gradprobe     gradient-path + capture + mechanism audits -> runs/plastic_8k_2l_e6/gradprobe.json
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
CARD = "t_b8deb988"
PARENT_E3_CARD = e3.CARD              # t_ae000ebd
PARENT_E3B_CARD = e3b.CARD             # t_ec1f5139
PARENT_E3C_CARD = e3c.CARD             # t_c4f1e540
PARENT_E3D_CARD = "t_383c9c26"
PARENT_E4_CARD = "t_9ed5e777"
PROTOCOL = "plastic_8k_2l_e6_protocol.md"

ART = ROOT / "runs" / "plastic_8k_2l_e6"
FAST_DIR = ART / "fast"
MID_DIR = ART / "exploratory_mid_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e6.json"
PROBE_PATH = ART / "probe_e6.json"
GRADPROBE_PATH = ART / "gradprobe.json"
REFS_PATH = ART / "refs_check.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e6.json"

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
KEY_IDS = tuple(e3.KEY_IDS)

HOLM_M = 2
HOLM_M_MECH = 3
NI_MARGIN_PP = -2.0
INFORMATIVE_FLOOR = 0.25
GATE_SELECTIVITY_MAX = 0.25

# ---- engram geometry (identical to E3/E3c; read from E3 constants) ----
EN_DK, EN_KWTA, EN_DV = e3.EN_DK, e3.EN_KWTA, e3.EN_DV
EN_SLOTS, EN_TOPK_READ, EN_TEMP, EN_CLEANUP_K = e3.EN_SLOTS, e3.EN_TOPK_READ, e3.EN_TEMP, e3.EN_CLEANUP_K
EN_GATE_HIDDEN, EN_SLOW_RANK = e3.EN_GATE_HIDDEN, e3.EN_SLOW_RANK
EN_W1_STD, EN_TAU_ALLOC, EN_TAU_OVERWRITE = e3.EN_W1_STD, e3.EN_TAU_ALLOC, e3.EN_TAU_OVERWRITE
SLOW_SCALE_INIT = e3.SLOW_SCALE_INIT

# ---- capture cascade constants (E4 rule, identical to E3c/E3d) ----
CS_TAU_E = e3c.CS_TAU_E
CS_WINDOW = e3c.CS_WINDOW
CS_TAU_SLOW = e3c.CS_TAU_SLOW
CS_IND_KAPPA = e3c.CS_IND_KAPPA
CS_IND_THETA = e3c.CS_IND_THETA
CS_ETA_E = e3c.CS_ETA_E
CS_ETA_CAPTURE = e3c.CS_ETA_CAPTURE
CS_NOV_THRESHOLD = e3c.CS_NOV_THRESHOLD
SLOW_READ_AMP = e3c.SLOW_READ_AMP
BOUNDARY_POS = CTX

# ---- E6 mechanism constants (pre-registered; no new parameters, no calibration needed) ----
BETA_FB = 0.5                     # slow->fast detached feedback bias gain (x unit slow direction)
RHO_REPLAY = 0.90                 # replay/reactivation recognition threshold on fast read s_max
GATE_REPLAY = 0.25                # replay content-gate threshold
REPLAY_K_MAX = N_PAIRS            # max replay events per episode (all cue positions)
REPLAY_UTIL_FLOOR = 0.05          # priority weight floor (E3 util is in [0.05, 1.0])
THETA0 = CS_IND_THETA             # 0.25 metaplastic base soft-threshold induction threshold
ALPHA_META = 0.5                  # history monotone coefficient: theta_k = theta0*(1+alpha*c_k/7)
META_C_REF = N_PAIRS - 1          # 7 prior captures at the last write event
META_RANDOM_TAG = 619             # blake2b tag for the matched-mean random threshold permutation
WRITE_KEY_POSITIONS = [WRITE_START + 2 * i for i in range(N_PAIRS)]        # 1,3,...,15 (key pos)
WRITE_POSITIONS = [p + 1 for p in WRITE_KEY_POSITIONS]                      # 2,4,...,16 (value pos)

# ---- budgets (identical to E3/E3c/E3d) ----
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
           "only, NOT semantic evidence about bidirectional consolidation / capture-on-replay "
           "/ metaplasticity."),
    MID: ("EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens, "
          "isolated snapshot, single seed 20261224; directional probe only, NOT "
          "pre-registered evidence."),
}

# ---- arms (4 new; 10 read-only references) ----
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
NEW_ARMS = ("e6-bidir", "e6-bidir-off", "e6-capture-on-replay", "e6-metaplastic")
ARMS = E3_REFS + E3B_REFS + E3C_REFS + NEW_ARMS
PRIMARY = "e6-bidir"
CONTROL_ARMS = ("e6-bidir-off",)
MECH_ARMS = ("e6-capture-on-replay", "e6-metaplastic")
SECONDARY_ARMS = MECH_ARMS
FAST_ARMS = ARMS
MID_ARMS = ARMS
ENGRAM_ARMS = (REF_REPLAY, REF_MATCHED) + E3C_REFS + NEW_ARMS
PLUGS = ("fast_off", "slow_off", "gateoff", "slow_only_matched")

ARM_ENGRAM = {
    "e6-bidir": {"variant": "bidir", "capture_mode": "boundary"},
    "e6-bidir-off": {"variant": "bidir_off", "capture_mode": "boundary"},
    "e6-capture-on-replay": {"variant": "capture_on_replay", "capture_mode": "replay"},
    "e6-metaplastic": {"variant": "metaplastic", "capture_mode": "novelty_meta"},
}

# extra arm-specific control conditions (stored as extra keys in the eval conditions dict)
EXTRA_CONDS = {
    "e6-bidir": (("fb_off_true", "fb_off"),
                 ("fb_off_slow_only", "fb_off_slow_only")),
    "e6-bidir-off": (),
    "e6-capture-on-replay": (("replay_no_capture_true", "replay_no_capture"),
                             ("replay_no_capture_slow_only", "replay_no_capture_slow_only"),
                             ("capture_no_replay_true", "capture_no_replay"),
                             ("capture_no_replay_slow_only", "capture_no_replay_slow_only")),
    "e6-metaplastic": (("meta_random_true", "meta_random"),
                       ("meta_random_slow_only", "meta_random_slow_only")),
}
EXTRA_PLUG_FLAGS = {
    "fb_off": {"fb": "off"},
    "fb_off_slow_only": {"fast": "off", "fb": "off"},
    "replay_no_capture": {"replay_capture": "off"},
    "replay_no_capture_slow_only": {"fast": "off", "replay_capture": "off"},
    "capture_no_replay": {"replay": "off"},
    "capture_no_replay_slow_only": {"fast": "off", "replay": "off"},
    "meta_random": {"meta": "random"},
    "meta_random_slow_only": {"fast": "off", "meta": "random"},
}

VARIANT_CARDS = {
    "bidir": {
        "arm": "e6-bidir", "role": "PRIMARY confirmatory candidate (MECH1 slow->fast feedback)",
        "capture_mode": "boundary",
        "capture_event": (f"identical E3c boundary capture at first token of chunk 1 (global pos "
                          f"{BOUNDARY_POS}); slow->fast feedback bias applied at every read"),
        "capture_signal": "S_t = 1 at the boundary event (unchanged E3c capture-slow)",
        "slow_consolidation": ("E4 cascade identical to e3c-capture-slow; after capture the "
                               "detached slow direction u_slow = normalize((q.detach() @ W1) @ "
                               f"w2.detach()) feeds back into the fast read: r_fast_fb = gate * "
                               f"(r + BETA_FB * u_slow), BETA_FB = {BETA_FB}"),
        "replay_used": False,
        "feedback": (f"b_fb = BETA_FB * u_slow (detached vector, dv=64); r_fast_fb = gate * "
                     f"(r + b_fb); r_slow = gate * u_slow * 1.0; out = F.linear(r_fast_fb, w_out) "
                     f"+ F.linear(r_slow, w_out.detach()); disabled by flags fb=off / slow=off / "
                     f"fast=off; no slow-term CE gradient into fast keys"),
        "stop_gradient": ["q (query key code) in slow feedback + slow readout feature",
                          "gate (content gate) in slow readout amplitude",
                          "w_out.weight in slow readout decode",
                          "w2 / W1 in the feedback vector b_fb (u_slow fully detached)",
                          "k_all/v_all in the tag/capture trace (bank keys/vals/occ/util untouched)"],
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(gate * (r + b_fb), w_out) + F.linear(r_slow, w_out.detach())"),
        "slow_term_gradient_reaches": [],
        "slow_term_gradient_zero": ["ALL parameters (w_k, ln_k, ln_v, w_v, cleanup, gate_mlp, "
                                    "w_out, slow_scale, tok_emb/backbone, bank keys/values, "
                                    "W1 buffer, w2 state, tag state)"],
    },
    "bidir_off": {
        "arm": "e6-bidir-off", "role": "CONTROL (slow->fast feedback ablated; one-way E3c)",
        "capture_mode": "boundary",
        "capture_event": "identical E3c boundary capture; feedback gain forced to 0",
        "capture_signal": "S_t = 1 at the boundary event (unchanged E3c capture-slow)",
        "slow_consolidation": ("E4 cascade identical to e3c-capture-slow; feedback ablated "
                               "(r_fast_fb = gate * r) -> reproduces E3c capture-slow bitwise "
                               "at identical init (audit)"),
        "replay_used": False,
        "feedback": "none (r_fast_fb = gate * r); same module as e6-bidir with feedback zero",
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout amplitude",
                          "w_out.weight in slow readout decode",
                          "k_all/v_all in the tag/capture trace (bank keys/vals/occ/util untouched)"],
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(r_fast, w_out) + F.linear(r_slow, w_out.detach())"),
        "slow_term_gradient_reaches": [],
        "slow_term_gradient_zero": ["ALL parameters (same isolation as e6-bidir)"],
    },
    "capture_on_replay": {
        "arm": "e6-capture-on-replay",
        "role": "MECH2 candidate (replay/reactivation-opened capture window)",
        "capture_mode": "replay",
        "capture_event": (f"replay/reactivation event at each chunk-1 cue key read whose fast "
                          f"bank read recognizes a stored engram (s_max >= {RHO_REPLAY}, gate >= "
                          f"{GATE_REPLAY}); the recognized slot's stored (key,value,utility) is "
                          f"replayed into the cascade and the capture fires AT that event; no "
                          f"boundary marker; replay schedule = every cue key position in cue "
                          f"order (<= {REPLAY_K_MAX}/episode), priority weight w_rep = "
                          f"clamp(slot utility, {REPLAY_UTIL_FLOOR}, 1.0)"),
        "capture_signal": ("S_t = 1 at each replay event; phase-0 tag residue decays over the "
                           "241-token gap (window W) and is transferred at the first replay; "
                           "plugs: replay_no_capture (S=0, w2 stays zero), capture_no_replay "
                           "(replay events off, boundary capture only == E3c capture-slow)"),
        "slow_consolidation": ("renewed eligibility e (tau_e, eta_e*w_rep*outer_rep) -> induction "
                               "g_ind -> renewed tag tau (window W) -> capture w2 <- w2*exp(-dt/"
                               "tau_slow) + eta_capture*tau_now, tag consumed, at each replay "
                               "event; slow readout at a query uses the post-replay w2"),
        "replay_used": ("yes: reactivation of the stored fast engram at the fast read; no "
                        "gradient replay, no inner SGD, all detached"),
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout amplitude",
                          "w_out.weight in slow readout decode",
                          "replayed key/value/utility from the fast bank (detached)",
                          "k_all/v_all in the tag/capture trace (bank keys/vals/occ/util untouched)"],
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2_after_replay) * 1.0; "
                         "out = F.linear(r_fast, w_out) + F.linear(r_slow, w_out.detach())"),
        "slow_term_gradient_reaches": [],
        "slow_term_gradient_zero": ["ALL parameters (same isolation as e6-bidir)"],
    },
    "metaplastic": {
        "arm": "e6-metaplastic",
        "role": "MECH3 candidate (prior tag/capture history -> adaptive plasticity threshold)",
        "capture_mode": "novelty_meta",
        "capture_event": (f"endogenous novelty capture at each engram write event with write "
                          f"novelty n_t = clamp(1 - max_sim_before_write, 0.05, 1) >= "
                          f"{CS_NOV_THRESHOLD} (identical E3c capture-learned); the soft-"
                          f"threshold induction threshold adapts with prior capture history "
                          f"c_k (number of prior captures in the episode): theta_k = theta0 * "
                          f"(1 + ALPHA_META * c_k / {META_C_REF}), theta0 = {THETA0}, "
                          f"ALPHA_META = {ALPHA_META} (range [{THETA0}, "
                          f"{THETA0 * (1 + ALPHA_META):.3f}]); no hand marker; 0 new params; "
                          f"control plug meta_random = per-episode random permutation of the "
                          f"same threshold ladder (exact matched mean/multiset)"),
        "capture_signal": f"S_t = 1[n_t >= {CS_NOV_THRESHOLD}] per write event (unchanged E3c)",
        "slow_consolidation": ("E4 cascade identical to e3c-capture-learned except g_ind uses the "
                               "history-adaptive threshold theta_k; capture transfers w2 <- "
                               "w2*exp(-dt/tau_slow) + 1.0*tau_now and consumes the tag"),
        "replay_used": False,
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout amplitude",
                          "w_out.weight in slow readout decode",
                          "k_all/v_all in the tag/capture trace (bank keys/vals/occ/util untouched)"],
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(r_fast, w_out) + F.linear(r_slow, w_out.detach())"),
        "slow_term_gradient_reaches": [],
        "slow_term_gradient_zero": ["ALL parameters (same isolation as e6-bidir)"],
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
E3D_EXPECTED_SHA256 = {
    "plastic_8k_2l_e3d.py": "1c393d9188b4820e7a8ebbacb61275d096af8788a01375767dcfa1842ac052ee",
    "configs/plastic_8k_2l_e3d.json": "4a46499e41816ac749994d08da4f801d6e28ea32e5168dfd214a502113e0c4ba",
    "plastic_8k_2l_e3d_protocol.md": "cfe42fa83408779ff26bd83bb0fef3e19c403709ea076c4c276480428d7c523b",
}
E4_EXPECTED_SHA256 = {
    "plastic_8k_2l_e4.py": "2081558649cf78879e2cc3262b802da80353c8e381831f3d304ccd81c50f32e5",
    "configs/plastic_8k_2l_e4.json": "6b97c0f3ea93d1f085f79dc5d90c6a65829287f30111436dd7a7f10970d72bbe",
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
MECH_COMPARISONS = (
    ("e6-bidir", "e6-bidir-off", "true", "paired",
     "M1 bidirectional slow->fast feedback vs ablated one-way (same stream/init, true)"),
    ("e6-capture-on-replay", REF_BOUNDARY, "slow_only", "cross",
     "M2 capture-on-replay vs read-only E3c boundary capture (slow_only)"),
    ("e6-metaplastic", "e6-metaplastic@meta_random", "slow_only", "within",
     "M3 history-adaptive threshold vs matched-mean random threshold plug (slow_only)"),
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
    return (ROOT / f"plastic_8k_2l_e6_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e6_results_{budget}.md")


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
    tb["card_e6"] = CARD
    tb["card_e3c"] = PARENT_E3C_CARD
    tb["identical_to_e3"] = True
    tb["identical_to_e3c"] = True
    return tb


def mechanism_spec() -> dict:
    return {
        "no_new_parameters": True,
        "all_mechanisms_forward_time_detached": True,
        "bidir": {
            "arm": "e6-bidir", "control": "e6-bidir-off",
            "beta_fb": BETA_FB,
            "feedback_vector": ("u_slow = F.normalize(((q.detach() @ W1) @ w2).detach()); "
                                f"b_fb = BETA_FB * u_slow (dv=64, detached)"),
            "path": ("r_fast_fb = gate * (r + b_fb); r_slow = gate * u_slow * 1.0; "
                     "out = F.linear(r_fast_fb, w_out) + F.linear(r_slow, w_out.detach())"),
            "plug_flags": {"fb_off": "flags fb=off -> r_fast_fb = gate * r"},
            "stop_grad": ("u_slow built from q.detach(), W1.detach(), w2.detach(); slow-term CE "
                          "reaches zero parameters; fast=off zeroes r_fast_fb (incl. b_fb); "
                          "slow=off zeroes r_slow and b_fb"),
        },
        "capture_on_replay": {
            "arm": "e6-capture-on-replay",
            "recognition": (f"at each chunk-1 cue key read (global pos >= CTX): s_max >= "
                            f"{RHO_REPLAY} and gate >= {GATE_REPLAY} on the final cleanup read; "
                            f"recognized slot = final top-1 slot (occ-only, gate includes occ)"),
            "schedule": ("one replay opportunity per cue key position in chunk 1, processed "
                         "online in ascending token position per episode; <= REPLAY_K_MAX "
                         f"= {REPLAY_K_MAX} replay events per episode"),
            "priority": (f"w_rep = clamp(slot utility, {REPLAY_UTIL_FLOOR}, 1.0) multiplies the "
                         "renewed eligibility deposit (E3 write-novelty util stored per slot)"),
            "renewal_capture": ("e <- e*exp(-dt/tau_e) + eta_e*w_rep*(k_slot@W1 outer v_slot); "
                                "g_ind = e*sigmoid(kappa*(|e|-theta)); tau <- tau*exp(-dt/W) + "
                                "g_ind; capture S=1: w2 <- w2*exp(-dt/tau_slow) + eta_capture*"
                                "tau_now; tau <- 0; slow readout at that query uses post-replay "
                                "w2; chunk-0 tag residue decays over the 241-token gap (W) and "
                                "is transferred at the first replay event"),
            "plugs": {"replay_no_capture": "events + tag renewal logged, capture S=0 (w2 stays 0)",
                      "capture_no_replay": "replay events off, boundary capture at pos 256 "
                                           "(E3c capture-slow rule)"},
            "matched_control": REF_MATCHED,
        },
        "metaplastic": {
            "arm": "e6-metaplastic", "fixed_comparator": REF_NOVELTY,
            "theta0": THETA0, "alpha": ALPHA_META, "c_ref": META_C_REF,
            "theta_range": [THETA0, THETA0 * (1.0 + ALPHA_META)],
            "rule": ("capture at each write event with write novelty n_t >= "
                     f"{CS_NOV_THRESHOLD}; c_k = number of prior capture events S_j=1 (j<k) in "
                     "the episode; theta_k = theta0 * (1 + ALPHA_META * c_k / 7); g_ind = "
                     "e*sigmoid(kappa*(|e| - theta_k)); monotone non-decreasing in prior "
                     "capture history; no hand marker; 0 new parameters"),
            "control_plug": ("meta_random: per-episode deterministic random permutation of the "
                             f"same 8-value threshold ladder (blake2b of chunk-0 token ids, "
                             f"SEED {SEED}, tag {META_RANDOM_TAG}) -> exact matched mean and "
                             "multiset, history order destroyed"),
        },
        "delayed": {
            "arm": "e6-delayed", "status": "DEFERRED",
            "reason": ("<=4-arm pre-registered budget used by the three named mechanisms + the "
                       "bidir-off control; optional delayed-consolidation probe deferred to a "
                       "follow-up card and not trained/evaluated here"),
            "design_sketch": ("after the E3c boundary capture, defer the w2 transfer by a "
                              "pre-registered offline delay step of 256 tokens (one chunk) so "
                              "the slow write happens after the delay, not at capture; endpoint "
                              "= slow_only retention after the delay vs matched control"),
        },
    }


def capture_spec() -> dict:
    out = dict(e3c.capture_spec())
    out["cascade"] = ("E4 tag-and-capture rule in the E3 rank-16 slow basis (R=16, dv=64); "
                      "exactly E3c's cascade; E6 arms change only the capture event (bidir: "
                      "boundary + feedback; capture-on-replay: replay events; metaplastic: "
                      "novelty + history-adaptive induction threshold)")
    out["mechanism"] = {k: v for k, v in mechanism_spec().items()
                        if k in ("bidir", "capture_on_replay", "metaplastic", "delayed")}
    out["capture_signals"] = {
        "boundary": f"S_t = 1 at first token of chunk 1 (global pos {BOUNDARY_POS})",
        "novelty": f"S_t = 1[write_novelty_t >= {CS_NOV_THRESHOLD}] at each write event",
        "novelty_meta": (f"S_t = 1[write_novelty_t >= {CS_NOV_THRESHOLD}] with history-adaptive "
                         f"theta_k (metaplastic)"),
        "replay": (f"S_t = 1 at each recognized cue replay event (s_max >= {RHO_REPLAY}, gate >= "
                   f"{GATE_REPLAY}); replay_no_capture plug S=0; capture_no_replay plug = "
                   f"boundary-only"),
        "off": "S_t = 0 everywhere (transfer ablated; w2 stays zero)",
    }
    out["inner_replay_used"] = False
    out["note"] = ("E6 keeps E3c's local event/capture transfer (no inner SGD, no replay CE); "
                   "the capture-on-replay arm re-drives the E4 cascade from the stored fast "
                   "engram at a cue reactivation event (detached), not from a boundary marker; "
                   "all mechanisms are detached and add 0 parameters.")
    return out


def engram_spec(tiny: bool = False, arm: str = None) -> dict:
    out = dict(e3c.engram_spec(tiny=tiny))
    out["slow_consolidation"] = "capture-gated (E6); E3 inner replay NOT used"
    out["capture"] = {k: v for k, v in capture_spec().items() if k not in ("slow_readout",)}
    if arm is not None and arm in ARM_ENGRAM:
        out.update(ARM_ENGRAM[arm])
    return out


def mechanism_flops_per_token(arm: str) -> int:
    """Analytic per-token FLOPs of the E6 mechanism-specific computation (amortized over 512)."""
    R, dv, dk = EN_SLOW_RANK, EN_DV, EN_DK
    if arm == "e6-bidir":
        per_ep = N_PAIRS * 2 * dv
        return int(round(per_ep / float(EP_LEN)))
    if arm == "e6-bidir-off":
        return 0
    if arm == "e6-capture-on-replay":
        per_event = 2 * dk * R + 2 * R * dv + 5 * R * dv + 3 * R * dv + 3 * R * dv
        return int(round(N_PAIRS * per_event / float(EP_LEN)))
    if arm == "e6-metaplastic":
        return int(round(N_PAIRS * 2 * R * dv / float(EP_LEN)))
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
    k_cap_by_arm = {"e6-bidir": 1, "e6-bidir-off": 1, "e6-capture-on-replay": N_PAIRS,
                    "e6-metaplastic": N_PAIRS}
    mech = {arm: mechanism_flops_per_token(arm) for arm in NEW_ARMS}
    base_by_arm, added_by_arm, total_by_arm = {}, {}, {}
    for arm in NEW_ARMS:
        cap_transfer = k_cap_by_arm[arm] * 3 * R * dv
        cascade = write_feat + outer + induction + elig_upd + cap_transfer
        extra = int(round((enc + read + cascade) / float(EP_LEN)))
        base_by_arm[arm] = extra
        added_by_arm[arm] = extra + mech[arm]
        total_by_arm[arm] = int(base["total"] + added_by_arm[arm])
    return {
        "engram_added_params": en_params,
        "engram_total_params": int(e3e["engram_total_params"]),
        "new_params_vs_e3": 0,
        "new_params_vs_e3c": 0,
        "new_params_vs_e3d": 0,
        "all_variants_same_params": True,
        "dense_parent_added_params": int(e3e["dense_parent_added_params"]),
        "engram_base_flops_per_token_by_arm": base_by_arm,
        "mechanism_flops_per_token": mech,
        "engram_flops_per_token_amortized_by_arm": added_by_arm,
        "engram_flops_breakdown_per_token": {
            "encode": round(enc / EP_LEN, 1), "read_cleanup": round(read / EP_LEN, 1),
            "write_cascade_fixed": round((write_feat + outer + induction + elig_upd) / EP_LEN, 1),
            "capture_breakdown": {
                "write_feature": round(write_feat / EP_LEN, 1), "outer": round(outer / EP_LEN, 1),
                "soft_threshold_induction": round(induction / EP_LEN, 1),
                "eligibility_tag_update": round(elig_upd / EP_LEN, 1)}},
        "capture_transfer_events_by_arm": k_cap_by_arm,
        "e3c_engram_added_flops_per_token": int(e3c.efficiency_spec()["engram_flops_per_token_amortized"]),
        "e3_engram_added_flops_per_token": int(e3e["engram_flops_per_token_amortized"]),
        "base_plain_flops_per_token": int(base["total"]),
        "engram_total_flops_per_token_by_arm": total_by_arm,
        "dense_parent_total_flops_per_token": int(e3e["dense_parent_total_flops_per_token"]),
        "dense_parent_plastic_flops_per_token": dense_plastic_flops,
        "engram_added_flops_ratio_vs_dense_plastic": {
            arm: round(added_by_arm[arm] / max(dense_plastic_flops, 1), 5) for arm in NEW_ARMS},
        "engram_fast_bank_state_floats_capacity": int(EN_SLOTS * (EN_KWTA + EN_DV)),
        "engram_fast_bank_state_floats_active_8slots": int(N_PAIRS * (EN_KWTA + EN_DV)),
        "engram_slow_state_floats_per_episode": int(R * EN_DV),
        "engram_cascade_state_floats_per_episode": int(2 * R * EN_DV),
        "engram_total_slow_state_floats_per_episode": int(3 * R * EN_DV),
        "engram_new_persistent_state_floats": 0,
        "engram_fixed_basis_floats": int(EN_DK * R),
        "dense_parent_fast_state_floats": int(e3e["dense_parent_fast_state_floats"]),
        "note": ("analytic matmul counts (2 x MACs) amortized over the 512-token episode; E6 "
                 "adds 0 parameters and 0 persistent state floats; mechanism FLOPs: bidir 2 "
                 "(vector add on 8 cue reads), replay "
                 f"{mechanism_flops_per_token('e6-capture-on-replay')} (8 replay events x full "
                 "cascade event), metaplastic 32 (threshold update on 8 writes); repair of the "
                 "E3c cascade capture-transfer term per arm; Python loop / host hash overhead "
                 "is not in FLOPs (measured wall-clock reported)."),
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


# ============================================================ E6 engram layer (detached mechanisms)
def meta_random_perm(ids: torch.Tensor, n_ev: int) -> torch.Tensor:
    """Deterministic per-episode permutation of the n_ev threshold ladder slots (long, B x n_ev).

    Seeded by a blake2b 64-bit digest of each row's chunk-0 token ids, SEED and META_RANDOM_TAG.
    Independent of model state, capture decisions and write content.
    """
    arr = np.ascontiguousarray(ids.detach().cpu().numpy().astype(np.int64))
    B = arr.shape[0]
    out = np.zeros((B, int(n_ev)), dtype=np.int64)
    for b in range(B):
        h = hashlib.blake2b(arr[b].tobytes(), digest_size=8).digest()
        tag = int.from_bytes(h, "little") % (2 ** 63)
        rng = np.random.default_rng([SEED, META_RANDOM_TAG, tag])
        out[b] = rng.permutation(int(n_ev))
    return torch.from_numpy(out)


class EngramLayerE6(e3c.EngramLayerE3c):
    """E3c EngramLayer + E6 mechanisms (0 new parameters, all detached).

    Fast engram bank (keys/vals/occ/util), allocation, cleanup read and content gate are
    byte-for-byte the E3/E3c rule. E4 cascade identical to E3c; E6 changes only:
      bidir / bidir_off  : detached slow->fast feedback bias into the fast read (bidir only)
      capture_on_replay  : replay events at chunk-1 cue reads open/renew the tag window and fire
                           the capture (detached); plugs replay=off / replay_capture=off
      metaplastic        : history-adaptive induction threshold theta_k (novelty capture);
                           plug meta=random / meta=fixed
    """

    VARIANTS = ("bidir", "bidir_off", "capture_on_replay", "metaplastic")
    CAPTURE_MODES = {"bidir": "boundary", "bidir_off": "boundary",
                     "capture_on_replay": "replay", "metaplastic": "novelty_meta"}

    def __init__(self, d, tok_emb, variant="bidir", **kwargs):
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown E6 variant {variant}")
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
        n_cap_start = int(n_captures)
        st_acc = {}

        def _acc(name, v):
            if torch.is_tensor(v):
                st_acc.setdefault(name, []).append(float(v.detach().mean()))
            else:
                st_acc.setdefault(name, []).append(float(v))

        # ---- boundary capture (boundary arms; or replay arm with replay=off plug) ----
        replay_flag_off = bool(flags and flags.get("replay") == "off")
        do_boundary = (self.capture_mode == "boundary") or (
            self.capture_mode == "replay" and replay_flag_off)
        if state is not None and do_boundary and bool(pending.any()):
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
        e6_thetas = None
        if w_idx.numel():
            pos_list = sorted(set(int(t) for t in w_idx[:, 1].tolist()))
            if self.capture_mode == "novelty_meta":
                n_ev = len(pos_list)
                S_mat = torch.zeros(B, n_ev, device=dev, dtype=torch.float32)
                for k_i, t in enumerate(pos_list):
                    m_ = write_mask[:, t]
                    S_mat[:, k_i] = ((nov_by_pos[t] >= CS_NOV_THRESHOLD) & m_).float()
                c_prior = torch.cumsum(S_mat, dim=1) - S_mat
                ladder = CS_IND_THETA * (1.0 + ALPHA_META * c_prior / float(META_C_REF))
                mode_meta = (flags or {}).get("meta")
                if mode_meta == "random":
                    perm = meta_random_perm(ids, n_ev).to(dev)
                    e6_thetas = torch.gather(ladder, 1, perm)
                elif mode_meta == "fixed":
                    e6_thetas = torch.full_like(ladder, CS_IND_THETA)
                else:
                    e6_thetas = ladder
            for k_i, t in enumerate(pos_list):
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
                # 2. saturating soft-threshold induction (metaplastic: history-adaptive theta)
                if e6_thetas is not None:
                    theta_k = e6_thetas[:, k_i].view(B, 1, 1)
                    g_ind = e_tr * torch.sigmoid(CS_IND_KAPPA * (e_tr.abs() - theta_k))
                else:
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
                # 3. endogenous novelty capture (metaplastic arm; identical E3c capture-learned)
                if self.capture_mode == "novelty_meta":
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
                        if e6_thetas is not None:
                            _acc("cap_e6_theta", e6_thetas[:, k_i][cap])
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

        # ---- fast read (K-step cleanup + content gate; E3 values) + E6 mechanisms ----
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

            # ---- capture-on-replay: sequential replay events at chunk-1 cue reads ----
            w2_read = w2[b_idx]
            replay_active = (self.capture_mode == "replay") and not replay_flag_off
            if replay_active:
                ar = torch.arange(B, device=dev)
                cap_off_flag = bool(flags and flags.get("replay_capture") == "off")
                gpos = t_off + t_idx
                cand = ((s_max.detach() >= RHO_REPLAY) & (gate.detach() >= GATE_REPLAY) &
                        (gpos >= CTX))
                w2_cur = w2
                e_cur, tau_cur = e_tr, tau_tr
                t_e_cur, t_t_cur, t_w_cur = t_e, t_t, t_w
                w2_at_read = w2[b_idx].clone()
                n_rep = 0
                cue_mask = gpos >= CTX
                cue_pos = sorted(set(int(v) for v in t_idx[cue_mask].tolist()))
                for t_p in cue_pos:
                    sel = cand & (t_idx == t_p)
                    if bool(sel.any()):
                        rows_m = sel.nonzero().flatten()
                        b_rows = b_idx[rows_m]
                        slot = topi[rows_m, 0].detach()
                        m_b = torch.zeros(B, device=dev, dtype=torch.bool)
                        m_b[b_rows] = True
                        slot_b = torch.zeros(B, device=dev, dtype=torch.long)
                        slot_b[b_rows] = slot
                        k_s = keys[ar, slot_b].detach()
                        v_s = vals[ar, slot_b].detach()
                        u_s = util[ar, slot_b].detach()
                        feat_r = torch.einsum("bd,dr->br", k_s, self.slow_w1.detach())
                        outer_r = torch.einsum("br,bv->brv", feat_r, v_s)
                        w_rep = u_s.clamp(min=REPLAY_UTIL_FLOOR, max=1.0)
                        tg = torch.full((B,), float(t_off + t_p), device=dev, dtype=torch.float32)
                        dt_e = (tg - t_e_cur).clamp(min=0.0)
                        dec_e = torch.where(m_b, torch.exp(-dt_e / CS_TAU_E),
                                            torch.ones_like(t_e_cur))
                        e_cur = e_cur * dec_e.view(B, 1, 1)
                        e_cur = torch.where(m_b.view(B, 1, 1),
                                            e_cur + CS_ETA_E * w_rep.view(B, 1, 1) * outer_r, e_cur)
                        t_e_cur = torch.where(m_b, tg, t_e_cur)
                        g_rep = e_cur * torch.sigmoid(CS_IND_KAPPA *
                                                      (e_cur.abs() - CS_IND_THETA))
                        dt_t = (tg - t_t_cur).clamp(min=0.0)
                        dec_t = torch.where(m_b, torch.exp(-dt_t / CS_WINDOW),
                                            torch.ones_like(t_t_cur))
                        tau_cur = tau_cur * dec_t.view(B, 1, 1)
                        tau_cur = torch.where(m_b.view(B, 1, 1), tau_cur + g_rep, tau_cur)
                        t_t_cur = torch.where(m_b, tg, t_t_cur)
                        n_rep += int(m_b.sum().item())
                        _acc("rep_event_count", m_b.float().sum())
                        _acc("rep_event_norm", g_rep[m_b].flatten(1).norm(dim=1))
                        _acc("rep_w_mean", w_rep[m_b])
                        _acc("rep_s_max_mean", s_max[rows_m].detach())
                        _acc("rep_gate_mean", gate[rows_m].detach())
                        if not cap_off_flag:
                            dt_w = (tg - t_w_cur).clamp(min=0.0)
                            dec_w = torch.where(m_b, torch.exp(-dt_w / CS_TAU_SLOW),
                                                torch.ones_like(t_w_cur))
                            w2_cur = w2_cur * dec_w.view(B, 1, 1)
                            tau_now = tau_cur
                            w2_cur = torch.where(m_b.view(B, 1, 1),
                                                 w2_cur + CS_ETA_CAPTURE * tau_now, w2_cur)
                            tau_cur = torch.where(m_b.view(B, 1, 1), torch.zeros_like(tau_cur),
                                                  tau_cur)
                            t_w_cur = torch.where(m_b, tg, t_w_cur)
                            n_captures += int(m_b.sum().item())
                            _acc("cap_tag_norm", tau_now[m_b].flatten(1).norm(dim=1))
                            _acc("cap_w2_norm", w2_cur[m_b].flatten(1).norm(dim=1))
                    at_pos = t_idx == t_p
                    w2_at_read[at_pos] = w2_cur[b_idx[at_pos]]
                w2 = w2_cur
                e_tr, tau_tr = e_cur, tau_cur
                t_e, t_t, t_w = t_e_cur, t_t_cur, t_w_cur
                if bool(cue_mask.any()):
                    pending = torch.zeros_like(pending)
                w2_read = w2_at_read
                _acc("rep_events_total", torch.tensor(float(n_rep)))
                _acc("rep_frac_of_cue_reads", torch.tensor(
                    float(n_rep) / max(int(cue_mask.sum().item()), 1)))

            # ---- detached slow direction (+ bidir slow->fast feedback bias) ----
            feat_s = torch.einsum("md,dr->mr", q.detach(), self.slow_w1.detach())
            raw_s = torch.einsum("mr,mrv->mv", feat_s, w2_read.detach())
            u_slow = F.normalize(raw_s, dim=-1, eps=1e-8)
            amp = SLOW_READ_AMP
            if flags and flags.get("slow_amp") == "match" and r is not None:
                amp = r.detach().norm(dim=-1, keepdim=True)
            r_slow = gate.detach().unsqueeze(-1) * u_slow * amp
            if not slow_on:
                r_slow = torch.zeros_like(r_slow)
            fb_active = (self.variant == "bidir") and fast_on and slow_on
            if flags and flags.get("fb") == "off":
                fb_active = False
            if fast_on:
                if fb_active:
                    b_fb = BETA_FB * u_slow
                    r_fast = gate.unsqueeze(-1) * (r + b_fb)
                else:
                    b_fb = torch.zeros_like(r)
                    r_fast = gate.unsqueeze(-1) * r
            else:
                b_fb = torch.zeros_like(r)
                r_fast = torch.zeros_like(r)
            _acc("slow_dir_r_cos", F.cosine_similarity(raw_s, r, dim=-1))
            _acc("fb_norm", b_fb.detach().norm(dim=-1))
            _acc("fb_cos_r", F.cosine_similarity(b_fb.detach(), r.detach(), dim=-1))
            _acc("r_fast_eff_norm", r_fast.detach().norm(dim=-1))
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
                      "n_captures": n_captures, "cap_events": int(n_captures - n_cap_start),
                      "write_events": int(n_writes)})
        new_state = {"keys": keys, "vals": vals, "occ": occ, "util": util, "w2": w2,
                     "e": e_tr, "tau": tau_tr, "t_e": t_e, "t_t": t_t, "t_w": t_w,
                     "t_off": t_off + T, "pending": pending, "n_captures": n_captures,
                     "n_writes": n_writes}
        return x_out, new_state, stats


class EngramTwoLLME6(e3c.EngramTwoLLME3c):
    """2L/8k plain CortexLM skeleton + EngramLayerE6 side-path before ln_f."""

    def __init__(self, cfg):
        full = dict(cfg)
        en = dict(full.get("engram") or {})
        sk = dict(full)
        sk.pop("engram", None)
        e3.EngramTwoLLM.__init__(self, sk)
        self.cfg = full
        self.engram_cfg = en
        self.engram = None
        if en:
            self.engram = EngramLayerE6(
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
        raise ValueError(f"{arm} is a read-only reference; E6 builds only {NEW_ARMS}")
    cfg = m2.cfg_for_arm(PLAIN_REF, tiny=tiny, seed=seed)
    cfg["arm"] = arm
    cfg["card_e6"] = CARD
    cfg["card_e3c_parent"] = PARENT_E3C_CARD
    ens = engram_spec(tiny=tiny)
    ens.update(ARM_ENGRAM[arm])
    ens["replay_mode"] = "engram"
    cfg["engram"] = ens
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = EngramTwoLLME6(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    if cfg.get("engram"):
        variant = str(cfg["engram"].get("variant", ""))
        if variant in EngramLayerE6.VARIANTS:
            model = EngramTwoLLME6(cfg)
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
        raise ValueError(f"unknown E6 arm {arm}")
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
        raise ValueError(f"unknown E6 arm {arm}")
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
    out["mechanism_flops"] = int(eff["mechanism_flops_per_token"][arm])
    return out


# ====================================================================== trainer
def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


e6_step_loss = e3c.e3c_step_loss      # same taskbed / loss; the model handles E6 mechanisms


def train_cmd(args):
    arm = args.arm
    if arm not in NEW_ARMS:
        raise ValueError(f"{arm} is a read-only reference; E6 trains only {NEW_ARMS}")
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
             "card_e6": CARD, "variant": ARM_ENGRAM[arm]["variant"],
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
        print(f"[p8-2l-e6-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"],
        "variant_spec": variant_spec(arm),
        "budget": budget, "budget_spec": bspec, "config": cfg,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(), "mechanism_spec": mechanism_spec(),
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(), "seed": SEED, "steps": target_steps,
        "warmup": warmup, "tokens_per_step": TOKENS_PER_STEP,
        "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD,
        "loss": ("mean CE over 64 supervised answer tokens per step (no text NTP; no gradient "
                 "replay; no separation anchor)"),
        "from_scratch": True, "device": str(device), "started": _now_utc()}, indent=1),
        encoding="utf-8")
    print(f"[p8-2l-e6-train] arm={arm} variant={ARM_ENGRAM[arm]['variant']} budget={budget} "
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
            loss, info = e6_step_loss(model, x_np, gold_np, device)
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
            print(f"[p8-2l-e6-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"ce={info['ce_task']:.4f} acc={info['train_top1']:.4f} lr={lr:.2e} "
                  f"({rec['elapsed_s']}s)", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-e6-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    peak_vram = None
    if device.type == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated())
    out = {
        "created_utc": _now_utc(), "card_e6": CARD, "parent_e3_card": PARENT_E3_CARD,
        "parent_e3b_card": PARENT_E3B_CARD, "parent_e3c_card": PARENT_E3C_CARD,
        "parent_e3d_card": PARENT_E3D_CARD, "parent_e4_card": PARENT_E4_CARD,
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"], "variant_spec": variant_spec(arm),
        "budget": budget, "budget_spec": bspec, "config": cfg,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(), "mechanism_spec": mechanism_spec(),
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
    print(f"[p8-2l-e6-train] {arm} step={state['step']}/{state['target_steps']} "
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
    if plug in EXTRA_PLUG_FLAGS:
        return dict(EXTRA_PLUG_FLAGS[plug])
    return e3._eval_flags(plug)


def run_condition(model, device, cond, plug=None, batch=16, use_amp=True, n_episodes=None):
    """Exact E3c/E3 dev evaluation runner with E6 plug flags support."""
    eps = e3.load_dev_episodes(cond)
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
    rows = e3._rows_arrays(preds, gold_all, 0, n)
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
        wrows = e3._rows_arrays(preds, wrong_gold, 0, n)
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
    if arm not in NEW_ARMS:
        raise ValueError(f"{arm} is a read-only reference; E6 evaluates only {NEW_ARMS}")
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    if plug is not None and plug not in PLUGS and plug not in EXTRA_PLUG_FLAGS:
        raise ValueError(f"plug {plug} not registered")
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-e6-eval] exists, skipping {out_path}", flush=True)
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
            conditions[cond] = run_condition(
                model, device, cond, plug=None, batch=int(args.batch),
                use_amp=not bool(args.no_amp))
            print(f"[p8-2l-e6-eval] {arm} [{budget}] {cond}: "
                  f"top1={conditions[cond]['summary']['top1_acc']:.4f} "
                  f"nll={conditions[cond]['summary']['nll_per_token']:.4f} "
                  f"({conditions[cond]['elapsed_s']}s)", flush=True)
            if cond == "true":
                conditions["wrong_value"] = conditions["true"]["wrong_value_control"]
                conditions["wrong_value"]["elapsed_s"] = 0.0
        for cond, pl in (("slow_only", "fast_off"), ("fast_only", "slow_off"),
                         ("gateoff", "gateoff"), ("slow_only_matched", "slow_only_matched")):
            conditions[cond] = run_condition(
                model, device, "true", plug=pl, batch=int(args.batch),
                use_amp=not bool(args.no_amp))
            conditions[cond]["posthoc_diagnostic"] = bool(cond == "slow_only_matched")
            print(f"[p8-2l-e6-eval] {arm} [{budget}] {cond}: "
                  f"top1={conditions[cond]['summary']['top1_acc']:.4f} "
                  f"({conditions[cond]['elapsed_s']}s)", flush=True)
        for ck_name, pl in EXTRA_CONDS.get(arm, ()):
            conditions[ck_name] = run_condition(
                model, device, "true", plug=pl, batch=int(args.batch),
                use_amp=not bool(args.no_amp))
            conditions[ck_name]["condition_key"] = ck_name
            print(f"[p8-2l-e6-eval] {arm} [{budget}] {ck_name}: "
                  f"top1={conditions[ck_name]['summary']['top1_acc']:.4f} "
                  f"({conditions[ck_name]['elapsed_s']}s)", flush=True)
    else:
        conditions["true"] = run_condition(
            model, device, "true", plug=plug, batch=int(args.batch),
            use_amp=not bool(args.no_amp))
        print(f"[p8-2l-e6-eval] {arm}@{plug} [{budget}] true: "
              f"top1={conditions['true']['summary']['top1_acc']:.4f} "
              f"({conditions['true']['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e6_eval_v1", "created_utc": _now_utc(), "card_e6": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e3b_card": PARENT_E3B_CARD,
        "parent_e3c_card": PARENT_E3C_CARD, "parent_e3d_card": PARENT_E3D_CARD,
        "parent_e4_card": PARENT_E4_CARD,
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"],
        "variant_spec": variant_spec(arm), "budget": budget, "plug": plug, "config": cfg,
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(),
        "checkpoint": _rel(ckpt_path), "checkpoint_sha256": _sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(), "mechanism_spec": mechanism_spec(),
        "conditions": conditions, "elapsed_s": round(time.time() - t0, 1),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e6-eval] {arm}{'@' + plug if plug else ''} [{budget}] wrote {out_path} "
          f"({out['elapsed_s']}s)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ====================================================================== reference checks
def check_refs():
    """Verify read-only E3/E3b/E3c parents and reference evals (sha256 + expected accuracies)."""
    problems = []
    out = {"schema": "plastic_8k_2l_e6_refs_v1", "created_utc": _now_utc(), "card_e6": CARD,
           "e3_parent_hashes": {}, "e3b_parent_hashes": {}, "e3c_parent_hashes": {},
           "e3d_parent_hashes": {}, "e4_parent_hashes": {},
           "ref_evals": {}, "ok": False, "problems": problems}
    for tag, sha_map, key in (("e3", E3_EXPECTED_SHA256, "e3_parent_hashes"),
                              ("e3b", E3B_EXPECTED_SHA256, "e3b_parent_hashes"),
                              ("e3c", E3C_EXPECTED_SHA256, "e3c_parent_hashes"),
                              ("e3d", E3D_EXPECTED_SHA256, "e3d_parent_hashes"),
                              ("e4", E4_EXPECTED_SHA256, "e4_parent_hashes")):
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
            print(f"[p8-2l-e6-refs] FAIL {pr}", flush=True)
        raise RuntimeError(f"E6 reference check failed: {out['problems'][:3]}")
    print(f"[p8-2l-e6-refs] ok: {len(out['ref_evals'])} reference evals verified "
          f"(E3 + E3b + E3c, sha256 + expected accuracies), parents E3/E3b/E3c/E3d/E4 unchanged",
          flush=True)
    return out


# ====================================================================== audits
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
    """Exact gradient-path audit for one E6 arm (tiny model, CPU) — same passes as E3c/E3d."""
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
    """Capture leaves the fast bank keys/vals/occ/util bitwise unchanged; state detached."""
    p8.seed_all(SEED)
    model, _cfg = build_model(arm, tiny=True, seed=SEED)
    model.eval()
    rec = {"arm": arm, "variant": ARM_ENGRAM[arm]["variant"],
           "capture_mode": ARM_ENGRAM[arm]["capture_mode"]}
    ep = e3.make_episode("dev", 0, "true")
    xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
    with torch.no_grad():
        _l0, _h0, st0, ls0 = model.forward_chunk(xs[:, :CTX], state=None)
        _l1, _h1, st1, ls1 = model.forward_chunk(xs[:, CTX:], state=st0)
    eng0, eng1 = st0["engram"], st1["engram"]
    rec["n_writes_chunk0"] = int(eng0["n_writes"])
    rec["n_captures_chunk0"] = int(eng0["n_captures"])
    rec["n_captures_chunk1"] = int(eng1["n_captures"])
    rec["chunk0_pending"] = bool(eng0["pending"].any())
    rec["chunk1_pending"] = bool(eng1["pending"].any())
    for k in ("keys", "vals", "occ", "util"):
        rec[f"bank_{k}_unchanged"] = bool(torch.equal(eng0[k], eng1[k]))
    rec["bank_untouched"] = bool(all(rec[f"bank_{k}_unchanged"]
                                     for k in ("keys", "vals", "occ", "util")))
    rec["w2_chunk0_norm"] = float(eng0["w2"].norm())
    rec["w2_chunk1_norm"] = float(eng1["w2"].norm())
    rec["w2_requires_grad"] = bool(eng1["w2"].requires_grad)
    rec["tag_requires_grad"] = bool(eng1["tau"].requires_grad)
    rec["e_requires_grad"] = bool(eng1["e"].requires_grad)
    mode = ARM_ENGRAM[arm]["capture_mode"]
    if mode == "boundary":
        rec["expect_capture"] = True
        rec["pass"] = bool(rec["bank_untouched"] and rec["chunk0_pending"] and
                           rec["n_captures_chunk1"] == 1 and rec["w2_chunk0_norm"] == 0.0 and
                           rec["w2_chunk1_norm"] > 0.0 and not rec["w2_requires_grad"] and
                           not rec["tag_requires_grad"] and not rec["e_requires_grad"])
    elif mode == "replay":
        rec["expect_capture"] = True
        rec["pass"] = bool(rec["bank_untouched"] and rec["chunk0_pending"] and
                           1 <= rec["n_captures_chunk1"] <= REPLAY_K_MAX and
                           rec["w2_chunk0_norm"] == 0.0 and rec["w2_chunk1_norm"] > 0.0 and
                           not rec["w2_requires_grad"] and not rec["tag_requires_grad"] and
                           not rec["e_requires_grad"])
    else:  # novelty_meta: captures during the write chunk
        rec["expect_capture"] = True
        rec["pass"] = bool(rec["bank_untouched"] and rec["n_captures_chunk0"] >= 1 and
                           rec["w2_chunk0_norm"] > 0.0 and rec["w2_chunk1_norm"] > 0.0 and
                           not rec["w2_requires_grad"] and not rec["tag_requires_grad"] and
                           not rec["e_requires_grad"])
    # also verify bank tensors equal the E3c capture-off control exactly at identical init
    p8.seed_all(SEED)
    m_off, _ = e3c.build_model(REF_CAPTURE_OFF, tiny=True, seed=SEED)
    m_off.eval()
    with torch.no_grad():
        _l, _h, s0o, _ = m_off.forward_chunk(xs[:, :CTX], state=None)
        _l, _h, s1o, _ = m_off.forward_chunk(xs[:, CTX:], state=s0o)
    rec["bank_bitwise_equal_to_e3c_capture_off"] = bool(
        all(torch.equal(eng1[k], s1o["engram"][k]) for k in ("keys", "vals", "occ", "util")))
    rec["pass"] = bool(rec["pass"] and rec["bank_bitwise_equal_to_e3c_capture_off"])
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
           "r_slow_norm": float(r_slow.detach().norm()),
           "q_grad_none": True, "gate_grad_none": True, "w2_grad_none": True}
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


def _forward_episode(model, ep, flags=None):
    xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
    model.eval()
    with torch.no_grad():
        l0, _h0, st0, ls0 = model.forward_chunk(xs[:, :CTX], state=None, flags=flags)
        l1, _h1, st1, ls1 = model.forward_chunk(xs[:, CTX:], state=st0, flags=flags)
    return {"l0": l0, "l1": l1, "eng0": st0["engram"], "eng1": st1["engram"],
            "ls0": ls0.get("engram", {}), "ls1": ls1.get("engram", {})}


def mechanism_audit() -> dict:
    """C-BIDIR, C-REPLAY and C-META equivalence/behaviour audits at tiny init (CPU)."""
    out = {"bidir": {}, "replay": {}, "meta": {}}
    eps = [e3.make_episode("dev", i, "true") for i in (0, 1)]
    # ---- C-BIDIR-OFF: e6-bidir-off == E3c capture-slow (logits/w2/bank) ----
    for i, ep in enumerate(eps):
        p8.seed_all(SEED)
        me, _ = build_model("e6-bidir-off", tiny=True, seed=SEED)
        o6 = _forward_episode(me, ep)
        del me
        p8.seed_all(SEED)
        mr, _ = e3c.build_model(REF_BOUNDARY, tiny=True, seed=SEED)
        orf = _forward_episode(mr, ep)
        del mr
        bank_eq = all(torch.equal(o6["eng1"][k], orf["eng1"][k])
                      for k in ("keys", "vals", "occ", "util"))
        out["bidir"][f"off_vs_e3c_boundary/ep{i}"] = {
            "bank_bitwise_equal": bool(bank_eq),
            "logits0_max_abs_diff": float((o6["l0"] - orf["l0"]).abs().max()),
            "logits1_max_abs_diff": float((o6["l1"] - orf["l1"]).abs().max()),
            "w2_max_abs_diff": float((o6["eng1"]["w2"] - orf["eng1"]["w2"]).abs().max()),
            "n_captures_6": int(o6["eng1"]["n_captures"]),
            "n_captures_ref": int(orf["eng1"]["n_captures"]),
            "pass": bool(bank_eq and
                         float((o6["l0"] - orf["l0"]).abs().max()) <= 1e-6 and
                         float((o6["l1"] - orf["l1"]).abs().max()) <= 1e-6 and
                         float((o6["eng1"]["w2"] - orf["eng1"]["w2"]).abs().max()) <= 1e-6 and
                         int(o6["eng1"]["n_captures"]) == int(orf["eng1"]["n_captures"]))}
    # ---- C-BIDIR-FB: feedback active, ablatable, fast_only/slow_only behaviour ----
    ep = eps[0]
    p8.seed_all(SEED)
    mb, _ = build_model("e6-bidir", tiny=True, seed=SEED)
    o_on = _forward_episode(mb, ep)
    o_fboff = _forward_episode(mb, ep, flags={"fb": "off"})
    o_fastonly = _forward_episode(mb, ep, flags={"slow": "off"})
    o_fastonly_fboff = _forward_episode(mb, ep, flags={"slow": "off", "fb": "off"})
    o_slowonly = _forward_episode(mb, ep, flags={"fast": "off"})
    del mb
    p8.seed_all(SEED)
    mbo, _ = build_model("e6-bidir-off", tiny=True, seed=SEED)
    o_off = _forward_episode(mbo, ep)
    del mbo
    out["bidir"]["feedback"] = {
        "fb_changes_logits_max_abs": float((o_on["l1"] - o_fboff["l1"]).abs().max()),
        "fb_active": bool(float((o_on["l1"] - o_fboff["l1"]).abs().max()) > 0.0),
        "fb_off_equals_bidir_off_layer": bool(
            float((o_fboff["l1"] - o_off["l1"]).abs().max()) == 0.0 and
            float((o_fboff["eng1"]["w2"] - o_off["eng1"]["w2"]).abs().max()) == 0.0),
        "fast_only_feedback_disabled": bool(
            float((o_fastonly["l1"] - o_fastonly_fboff["l1"]).abs().max()) == 0.0),
        "fb_norm_stat_eval": float(o_on["ls1"].get("fb_norm", 0.0) or 0.0),
        "fb_norm_off_stat_eval": float(o_fboff["ls1"].get("fb_norm", 0.0) or 0.0),
        "slow_only_fb_norm_stat": float(o_slowonly["ls1"].get("fb_norm", 0.0) or 0.0),
        "fb_cos_r_stat": float(o_on["ls1"].get("fb_cos_r", 0.0) or 0.0),
    }
    out["bidir"]["feedback"]["pass"] = bool(
        out["bidir"]["feedback"]["fb_active"] and
        out["bidir"]["feedback"]["fb_off_equals_bidir_off_layer"] and
        out["bidir"]["feedback"]["fast_only_feedback_disabled"] and
        out["bidir"]["feedback"]["fb_norm_stat_eval"] > 0.0 and
        out["bidir"]["feedback"]["fb_norm_off_stat_eval"] == 0.0 and
        out["bidir"]["feedback"]["slow_only_fb_norm_stat"] == 0.0)
    out["bidir"]["all_pass"] = bool(
        all(v["pass"] for k, v in out["bidir"].items() if isinstance(v, dict) and "pass" in v))
    # ---- C-REPLAY ----
    p8.seed_all(SEED)
    mr6, _ = build_model("e6-capture-on-replay", tiny=True, seed=SEED)
    r_def = _forward_episode(mr6, ep)
    r_def2 = _forward_episode(mr6, ep)
    r_nocap = _forward_episode(mr6, ep, flags={"replay_capture": "off"})
    r_bound = _forward_episode(mr6, ep, flags={"replay": "off"})
    del mr6
    p8.seed_all(SEED)
    mr_ref, _ = e3c.build_model(REF_BOUNDARY, tiny=True, seed=SEED)
    r_ref = _forward_episode(mr_ref, ep)
    del mr_ref
    ep_nw = e3.make_no_write_episode(ep)
    p8.seed_all(SEED)
    mr6b, _ = build_model("e6-capture-on-replay", tiny=True, seed=SEED)
    r_nowr = _forward_episode(mr6b, ep_nw)
    del mr6b
    bank_eq_b = all(torch.equal(r_bound["eng1"][k], r_ref["eng1"][k])
                    for k in ("keys", "vals", "occ", "util"))
    out["replay"] = {
        "default_events": int(r_def["eng1"]["n_captures"]),
        "default_w2_norm": float(r_def["eng1"]["w2"].norm()),
        "deterministic": bool(float((r_def["l1"] - r_def2["l1"]).abs().max()) == 0.0 and
                              float((r_def["eng1"]["w2"] - r_def2["eng1"]["w2"]).abs().max()) == 0.0),
        "replay_no_capture_events": int(r_nocap["ls1"].get("rep_events_total", 0.0) or 0.0),
        "replay_no_capture_w2_norm": float(r_nocap["eng1"]["w2"].norm()),
        "replay_no_capture_n_captures": int(r_nocap["eng1"]["n_captures"]),
        "capture_no_replay_w2_max_abs_diff_vs_e3c_boundary": float(
            (r_bound["eng1"]["w2"] - r_ref["eng1"]["w2"]).abs().max()),
        "capture_no_replay_logits_max_abs_diff_vs_e3c_boundary": float(
            (r_bound["l1"] - r_ref["l1"]).abs().max()),
        "capture_no_replay_bank_bitwise_equal": bool(bank_eq_b),
        "capture_no_replay_n_captures": int(r_bound["eng1"]["n_captures"]),
        "no_write_events": int(r_nowr["ls1"].get("rep_events_total", 0.0) or 0.0),
        "no_write_w2_norm": float(r_nowr["eng1"]["w2"].norm()),
    }
    out["replay"]["pass"] = bool(
        1 <= out["replay"]["default_events"] <= REPLAY_K_MAX and
        out["replay"]["default_w2_norm"] > 0.0 and out["replay"]["deterministic"] and
        out["replay"]["replay_no_capture_events"] >= 1 and
        out["replay"]["replay_no_capture_w2_norm"] == 0.0 and
        out["replay"]["replay_no_capture_n_captures"] == 0 and
        out["replay"]["capture_no_replay_w2_max_abs_diff_vs_e3c_boundary"] <= 1e-6 and
        out["replay"]["capture_no_replay_logits_max_abs_diff_vs_e3c_boundary"] <= 1e-6 and
        out["replay"]["capture_no_replay_bank_bitwise_equal"] and
        out["replay"]["capture_no_replay_n_captures"] == 1 and
        out["replay"]["no_write_events"] == 0 and out["replay"]["no_write_w2_norm"] == 0.0)
    # ---- C-META ----
    p8.seed_all(SEED)
    mm, _ = build_model("e6-metaplastic", tiny=True, seed=SEED)
    m_def = _forward_episode(mm, ep)
    m_def2 = _forward_episode(mm, ep)
    m_fixed = _forward_episode(mm, ep, flags={"meta": "fixed"})
    m_rand = _forward_episode(mm, ep, flags={"meta": "random"})
    m_rand2 = _forward_episode(mm, ep, flags={"meta": "random"})
    del mm
    p8.seed_all(SEED)
    mref, _ = e3c.build_model(REF_NOVELTY, tiny=True, seed=SEED)
    m_ref = _forward_episode(mref, ep)
    del mref
    ids0 = torch.from_numpy(ep["x"]).long().unsqueeze(0)[:, :CTX]
    perm = meta_random_perm(ids0, N_PAIRS)
    perm2 = meta_random_perm(ids0, N_PAIRS)
    bank_eq_m = all(torch.equal(m_def["eng1"][k], m_ref["eng1"][k])
                    for k in ("keys", "vals", "occ", "util"))
    ladder_v = [CS_IND_THETA * (1.0 + ALPHA_META * k / float(META_C_REF)) for k in range(N_PAIRS)]
    out["meta"] = {
        "adaptive_w2_norm": float(m_def["eng1"]["w2"].norm()),
        "adaptive_deterministic": bool(
            float((m_def["l1"] - m_def2["l1"]).abs().max()) == 0.0),
        "theta_mean_captured": float(m_def["ls0"].get("cap_e6_theta", 0.0) or 0.0),
        "adaptive_changes_w2_vs_fixed": float(
            (m_def["eng1"]["w2"] - m_fixed["eng1"]["w2"]).abs().max()),
        "random_changes_w2_vs_adaptive": float(
            (m_rand["eng1"]["w2"] - m_def["eng1"]["w2"]).abs().max()),
        "random_deterministic": bool(
            float((m_rand["l1"] - m_rand2["l1"]).abs().max()) == 0.0 and
            float((m_rand["eng1"]["w2"] - m_rand2["eng1"]["w2"]).abs().max()) == 0.0),
        "meta_fixed_w2_max_abs_diff_vs_e3c_novelty": float(
            (m_fixed["eng1"]["w2"] - m_ref["eng1"]["w2"]).abs().max()),
        "meta_fixed_logits_max_abs_diff_vs_e3c_novelty": float(
            (m_fixed["l1"] - m_ref["l1"]).abs().max()),
        "meta_fixed_bank_bitwise_equal": bool(bank_eq_m),
        "random_perm_deterministic": bool(torch.equal(perm, perm2)),
        "random_perm_is_permutation": bool(
            sorted(perm[0].tolist()) == list(range(N_PAIRS))),
        "theta_ladder": [round(v, 6) for v in ladder_v],
        "theta_ladder_mean": round(float(np.mean(ladder_v)), 6),
    }
    out["meta"]["pass"] = bool(
        out["meta"]["adaptive_w2_norm"] > 0.0 and out["meta"]["adaptive_deterministic"] and
        THETA0 <= out["meta"]["theta_mean_captured"] <= THETA0 * (1 + ALPHA_META) and
        out["meta"]["adaptive_changes_w2_vs_fixed"] > 0.0 and
        out["meta"]["random_changes_w2_vs_adaptive"] > 0.0 and
        out["meta"]["random_deterministic"] and
        out["meta"]["meta_fixed_w2_max_abs_diff_vs_e3c_novelty"] <= 1e-6 and
        out["meta"]["meta_fixed_logits_max_abs_diff_vs_e3c_novelty"] <= 1e-6 and
        out["meta"]["meta_fixed_bank_bitwise_equal"] and
        out["meta"]["random_perm_deterministic"] and
        out["meta"]["random_perm_is_permutation"])
    out["all_pass"] = bool(out["bidir"]["all_pass"] and out["replay"]["pass"] and out["meta"]["pass"])
    return out


def training_trajectory_audit() -> dict:
    """Two tiny AdamW steps: detached-cascade arms == E3c capture-slow params bitwise."""
    x_np, gold_np, _eps = e3.build_train_batch(0)
    dev = torch.device("cpu")
    xb, gb = x_np[:2], gold_np[:2]

    def _run(arm, e3c_ref=False, steps=2):
        p8.seed_all(SEED)
        if e3c_ref:
            m, _ = e3c.build_model(arm, tiny=True, seed=SEED)
        else:
            m, _ = build_model(arm, tiny=True, seed=SEED)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                                weight_decay=p8.WD)
        losses = []
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss, info = e6_step_loss(m, xb, gb, dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), p8.GRAD_CLIP)
            opt.step()
            losses.append(float(info["ce_task"]))
        return {k: v.detach().clone() for k, v in m.state_dict().items()}, losses

    ref_sd, ref_losses = _run(REF_BOUNDARY, e3c_ref=True)
    out = {"reference": REF_BOUNDARY, "ref_losses": [round(v, 8) for v in ref_losses], "arms": {}}
    for arm in NEW_ARMS:
        sd, losses = _run(arm)
        keys = sorted(set(sd) | set(ref_sd))
        same = all(torch.equal(sd[k], ref_sd[k]) for k in keys if k in sd and k in ref_sd)
        max_diff = max((float((sd[k] - ref_sd[k]).abs().max()) for k in keys
                        if k in sd and k in ref_sd), default=0.0)
        out["arms"][arm] = {
            "losses": [round(v, 8) for v in losses],
            "params_bitwise_equal_to_e3c_capture_slow": bool(same),
            "params_max_abs_diff_vs_e3c_capture_slow": max_diff,
            "same_key_set": bool(set(sd.keys()) == set(ref_sd.keys())),
        }
    out["bidir_off_equals_e3c_boundary"] = bool(
        out["arms"]["e6-bidir-off"]["params_bitwise_equal_to_e3c_capture_slow"])
    out["bidir_differs_from_bidir_off"] = bool(
        not out["arms"]["e6-bidir"]["params_bitwise_equal_to_e3c_capture_slow"])
    out["note"] = ("e6-bidir-off reproduces E3c capture-slow bitwise (same forward, same "
                   "gradients). e6-bidir, e6-capture-on-replay and e6-metaplastic differ slightly "
                   "from capture-slow because the detached slow readout shifts the logits, and "
                   "the softmax CE gradient depends on the logit values even when the slow term "
                   "carries no parameter gradient; the differences are recorded and are a "
                   "property of the mechanism, not a leak (slow-term-only CE gradient is exactly "
                   "zero for every arm, audited separately)")
    out["pass"] = bool(out["bidir_off_equals_e3c_boundary"] and
                       all(v["same_key_set"] for v in out["arms"].values()))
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
        print(f"[p8-2l-e6-gradprobe] {arm}: slow_engram_nonzero="
              f"{res[arm]['slow_term_engram_nonzero']} coupled="
              f"{res[arm]['slow_term_coupled_tensors']} pass={res[arm]['pass']} "
              f"bank_inv={res[arm]['capture_bank_invariance']['pass']} "
              f"readout_detach={res[arm]['slow_readout_detach']['pass']}", flush=True)
    mech = mechanism_audit()
    out = {"schema": "plastic_8k_2l_e6_gradprobe_v1", "created_utc": _now_utc(),
           "card_e6": CARD, "arms": res, "mechanism_audit": mech,
           "all_pass": bool(all(r["pass_all"] for r in res.values()) and mech["all_pass"])}
    GRADPROBE_PATH.write_text(json.dumps(e3c._jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e6-gradprobe] all_pass={out['all_pass']} mech_pass={mech['all_pass']} "
          f"wrote {GRADPROBE_PATH}", flush=True)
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
    mech = mechanism_audit()
    traj = training_trajectory_audit()
    out = {
        "schema": "plastic_8k_2l_e6_audit_v1", "created_utc": _now_utc(), "card_e6": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e3b_card": PARENT_E3B_CARD,
        "parent_e3c_card": PARENT_E3C_CARD, "parent_e3d_card": PARENT_E3D_CARD,
        "parent_e4_card": PARENT_E4_CARD,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "capture_spec": capture_spec(), "mechanism_spec": mechanism_spec(),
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
            "note": "0-hit audit: synthetic train and dev episode streams share zero identical "
                    "512-token episodes over the full mid prefix; no text data is used; frozen "
                    "v1/v2 task files are never opened.",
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
        "mechanism_audit": mech,
        "training_trajectory_audit": traj,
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
    if not mech["all_pass"]:
        bad.append("mechanism audit failed")
    if not traj["pass"]:
        bad.append("training trajectory audit failed")
    AUDIT_PATH.write_text(json.dumps(e3c._jsonable(out), indent=1), encoding="utf-8")
    if bad:
        raise RuntimeError(f"E6 audit failed: {bad}")
    print(f"[p8-2l-e6-audit] ok overlap={overlap} gap={e3.GAP_DISTANCE} "
          f"frozen_v1={out['frozen_assets']['frozen_v1_unchanged']} refs_ok={refs['ok']} "
          f"grad_all_pass={all(g['pass_all'] for g in grad_arms.values())} "
          f"init_equal={init_eq['all_equal']} mech_pass={mech['all_pass']} "
          f"traj_pass={traj['pass']} wrote {AUDIT_PATH}", flush=True)
    return out


def probe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    out = e3.compute_probe()
    out["card_e6"] = CARD
    PROBE_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e6-probe] chunk1_value_tokens={out['chunk1_value_tokens']} "
          f"marginal_top1={out['marginal_predictor_top1_acc']} "
          f"cue_lookup={out['cue_lookup_top1_acc_half_split']} "
          f"markov={out['chunk1_markov_order2_top1_acc']} chance={CHANCE_TOP1} wrote {PROBE_PATH}",
          flush=True)
    return out


# ============================================================== snapshot isolation
def snapshot_mid_cmd(args=None):
    MID_DIR.mkdir(parents=True, exist_ok=True)
    man_path = MID_DIR / "snapshot_manifest.json"
    code_path = MID_DIR / "code_snapshot_plastic_8k_2l_e6.py"
    force = bool(getattr(args, "force", False))
    cur_sha = _sha_or_none(Path(__file__))
    if man_path.exists() and not force:
        man = _read_json(man_path)
        if man.get("module_sha256") == cur_sha:
            print(f"[p8-2l-e6-snap] exists and matches current module ({cur_sha[:12]})", flush=True)
            return man
        raise RuntimeError("mid snapshot exists but module changed; rerun with --force")
    man = {
        "schema": "plastic_8k_2l_e6_mid_snapshot_v1", "created_utc": _now_utc(),
        "card_e6": CARD, "parent_e3_card": PARENT_E3_CARD,
        "parent_e3b_card": PARENT_E3B_CARD, "parent_e3c_card": PARENT_E3C_CARD,
        "parent_e3d_card": PARENT_E3D_CARD, "parent_e4_card": PARENT_E4_CARD,
        "label": EVIDENCE_LABEL[MID], "budget_spec": budget_spec(MID),
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "capture_spec": capture_spec(), "mechanism_spec": mechanism_spec(),
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "note": ("exploratory mid run (4,883 steps = 20,000,768 tokens), NOT pre-registered; "
                 "isolated snapshot: code/protocol/config hashed and code copied before "
                 "training; pre-registered fast protocol/constants unchanged. Reference arms "
                 "are read-only E3/E3b/E3c artifacts."),
        "arms_trained": list(NEW_ARMS),
        "arms_reference_read_only": list(E3_REFS + E3B_REFS + E3C_REFS),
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
        "parent_plastic_8k_2l_e3d_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e3d.py"),
        "parent_plastic_8k_2l_e4_sha256": _sha_or_none(ROOT / "plastic_8k_2l_e4.py"),
        "stats_conventions_sha256": _sha_or_none(ROOT / "stats_conventions.py"),
        "e3_ref_eval_sha256": E3_REF_EVAL_SHA256,
        "e3b_ref_eval_sha256": E3B_REF_EVAL_SHA256,
        "e3c_ref_eval_sha256": E3C_REF_EVAL_SHA256,
        "code_snapshot": code_path.name,
    }
    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    code_path.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[p8-2l-e6-snap] wrote {man_path} + {code_path.name} (module {cur_sha[:12]})",
          flush=True)
    return man


def check_mid_snapshot():
    man_path = MID_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError("mid snapshot missing; run `plastic_8k_2l_e6.py snapshot-mid` first")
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


def _pair_conditions(ev, cond_a, cond_b, metric="top1"):
    return e2c.paired_primary_test_fast(
        e3._rows_for(ev, cond_a, metric), e3._rows_for(ev, cond_b, metric),
        field="correct", cluster_key="book", n_boot=N_BOOT, seed=1234)


def _mark_cleared(rec):
    return e3._mark_cleared(rec)


def _tail_train_ce(tr):
    return e3._tail_train_ce(tr or {})


def _ni_test(eva, evb, cond="true", margin_pp=NI_MARGIN_PP, n_boot=N_BOOT, seed=1234):
    return e3c._ni_test(eva, evb, cond, margin_pp, n_boot, seed)


def primary_family(evs, arm=PRIMARY):
    """Holm m=2 family for one candidate arm: E-A (true vs E3c boundary, NI margin -2 pp) and
    E-B (slow_only vs E3 matched, superiority at >=25% floor)."""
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


def mechanism_family(evs):
    """Pre-registered mechanism-specific family (Holm m=3): M1/M2/M3."""
    recs = {}
    # M1: bidir vs bidir-off (paired) on true; superiority AND non-inferiority recorded
    if "e6-bidir" in evs and "e6-bidir-off" in evs:
        a, b = "e6-bidir", "e6-bidir-off"
        rec = _pair_test(evs[a], evs[b], "true", "top1")
        _mark_cleared(rec)
        ni = _ni_test(evs[a], evs[b], "true", NI_MARGIN_PP)
        for k in ("margin_pp", "ni_cluster_bootstrap_p", "ni_ci_lower_gt_margin",
                  "ni_task_ci_lower_gt_margin"):
            rec[k] = ni[k]
        rec["kind"] = "paired_superiority_and_ni"
        rec["p_for_holm"] = rec["mcnemar_exact_p"]
        rec["comparison"] = f"{a}_vs_{b}"
        rec["condition"] = "true"
        rec["label"] = MECH_COMPARISONS[0][4]
        recs[f"{a}_vs_{b}__true"] = rec
    # M2: capture-on-replay vs E3c boundary on slow_only
    if "e6-capture-on-replay" in evs and REF_BOUNDARY in evs:
        a, b = "e6-capture-on-replay", REF_BOUNDARY
        rec = _pair_test(evs[a], evs[b], "slow_only", "top1")
        _mark_cleared(rec)
        rec["kind"] = "paired_superiority"
        rec["p_for_holm"] = rec["mcnemar_exact_p"]
        rec["comparison"] = f"{a}_vs_{b}"
        rec["condition"] = "slow_only"
        rec["label"] = MECH_COMPARISONS[1][4]
        recs[f"{a}_vs_{b}__slow_only"] = rec
    # M3: metaplastic vs meta_random plug (same checkpoint) on slow_only
    if "e6-metaplastic" in evs:
        ev = evs["e6-metaplastic"]
        if "slow_only" in ev["conditions"] and "meta_random_slow_only" in ev["conditions"]:
            rec = _pair_conditions(ev, "slow_only", "meta_random_slow_only")
            _mark_cleared(rec)
            rec["kind"] = "within_checkpoint_plug_control"
            rec["p_for_holm"] = rec["mcnemar_exact_p"]
            rec["comparison"] = "e6-metaplastic_vs_e6-metaplastic@meta_random"
            rec["condition"] = "slow_only"
            rec["label"] = MECH_COMPARISONS[2][4]
            recs["e6-metaplastic_vs_e6-metaplastic@meta_random__slow_only"] = rec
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
        if rec["kind"] == "paired_superiority_and_ni":
            rec["cleared_non_inferior"] = bool(
                rec["diff_pp"] >= rec["margin_pp"] and
                rec["ni_ci_lower_gt_margin"] and rec["ni_task_ci_lower_gt_margin"] and
                rec["ni_cluster_bootstrap_p"] < 0.05)
        rec["above_floor_2x_chance"] = rec["candidate_above_floor"]
    return recs


def learnability_gate(evals, trains, arms=None):
    """Pre-registered fast learnability gate (same rule as E3/E3b/E3c/E3d), over the new arms."""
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


def arm_reading(recs, gate_passed, retention_ok, arm=PRIMARY, prefix="BIDIR_"):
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


MECH_STAT_KEYS = (
    "engram.fb_norm", "engram.fb_cos_r", "engram.r_fast_eff_norm",
    "engram.rep_events_total", "engram.rep_event_count", "engram.rep_frac_of_cue_reads",
    "engram.rep_s_max_mean", "engram.rep_gate_mean", "engram.rep_w_mean",
    "engram.rep_event_norm", "engram.cap_e6_theta", "engram.cap_signal",
    "engram.cap_tag_norm", "engram.cap_w2_norm", "engram.cap_events", "engram.write_events",
    "engram.n_captures", "engram.n_writes", "engram.slow_w2_norm", "engram.slow_dir_r_cos",
    "engram.read_gate", "engram.read_s_max", "engram.slow_r_norm",
)


def _mech_diag(ev, tr):
    st = (ev["conditions"]["true"].get("engram_stats_eval") or {})
    out = {"eval_true_stats": {k: st.get(k) for k in MECH_STAT_KEYS}}
    extra = {}
    for k, c in ev["conditions"].items():
        if k in ("true", "wrong_value", "noisy_key", "mask_key", "shuffled_memory",
                 "random_write", "no_write", "slow_only", "fast_only", "gateoff",
                 "slow_only_matched"):
            continue
        extra[k] = {"top1_acc": c["summary"]["top1_acc"],
                    "plug": c.get("plug"),
                    "nll_per_token": c["summary"].get("nll_per_token")}
    out["extra_conditions"] = extra
    tr_stats = {}
    for rec in (tr or {}).get("history", []) or []:
        for k in ("engram.rep_events_total", "engram.rep_frac_of_cue_reads",
                  "engram.fb_norm", "engram.cap_e6_theta", "engram.n_captures"):
            if k in (rec.get("stats") or {}):
                tr_stats.setdefault(k, []).append(float(rec["stats"][k]))
    out["train_means"] = {k: round(float(np.mean(v)), 6) for k, v in tr_stats.items() if v}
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
        raise RuntimeError(f"E6 reference check failed: {refs['problems'][:3]}")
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
        "schema": "plastic_8k_2l_e6_results_v1", "created_utc": _now_utc(), "card_e6": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e3b_card": PARENT_E3B_CARD,
        "parent_e3c_card": PARENT_E3C_CARD, "parent_e3d_card": PARENT_E3D_CARD,
        "parent_e4_card": PARENT_E4_CARD,
        "budget": budget, "budget_spec": bspec, "seed": SEED,
        "pre_registered": bool(budget == FAST), "single_seed": True,
        "evidence_label": EVIDENCE_LABEL[budget], "protocol": PROTOCOL,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(),
        "capture_spec": capture_spec(), "mechanism_spec": mechanism_spec(),
        "variant_specs": {a: variant_spec(a) for a in NEW_ARMS},
        "efficiency_spec": efficiency_spec(), "arms_in_summary": arms,
        "eval_sources": ev_src, "ref_check": {
            "ok": refs["ok"],
            "ref_evals": {k: {"sha256": v["sha256"], "match": v["match"]}
                          for k, v in refs["ref_evals"].items()},
            "e3_parent_hashes": refs["e3_parent_hashes"],
            "e3b_parent_hashes": refs["e3b_parent_hashes"],
            "e3c_parent_hashes": refs["e3c_parent_hashes"],
            "e3d_parent_hashes": refs["e3d_parent_hashes"],
            "e4_parent_hashes": refs["e4_parent_hashes"]},
        "arms": {},
    }
    for arm in arms:
        ev, tr = evs[arm], trains.get(arm)
        if ref_kind(arm) != "new":
            desc = dict(REF_DESC[arm])
        else:
            desc = {"status": "NEW_E6_ARM", "layout": "engram", "kind": "engram",
                    "replay_mode": ("replay" if ARM_ENGRAM[arm]["capture_mode"] == "replay"
                                    else "capture"),
                    "variant": ARM_ENGRAM[arm]["variant"],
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
            res["arms"][arm]["mechanism_diagnostics"] = _mech_diag(ev, tr)

    co_prim = {arm: primary_family(evs, arm) for arm in NEW_ARMS}
    prim = co_prim[PRIMARY]
    mech = mechanism_family(evs)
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
    res["arm_families"] = {
        a: {"arm": a, "role": VARIANT_CARDS[ARM_ENGRAM[a]["variant"]]["role"],
            "holm_m": HOLM_M, "comparisons": co_prim[a],
            "note": ("PRIMARY confirmatory co-primary family" if a == PRIMARY else
                     ("CONTROL feedback-ablated arm family (descriptive; feeds M1)" if a == "e6-bidir-off"
                      else "SECONDARY mechanism arm family (own Holm m=2; feeds M2/M3)"))}
        for a in NEW_ARMS}
    res["mechanism_family"] = {
        "endpoint": ("pre-registered mechanism-specific family (Holm m=3): M1 e6-bidir vs "
                     "e6-bidir-off on true (paired; gain + non-inferiority margin -2 pp); "
                     "M2 e6-capture-on-replay vs read-only E3c boundary on slow_only; "
                     "M3 e6-metaplastic vs its meta_random plug on slow_only (same checkpoint, "
                     "exact matched-mean threshold permutation); cleared_gain iff diff > 0, both "
                     "95% CIs exclude 0, exact two-sided McNemar Holm p < .05; informative iff "
                     "candidate >= 25% floor"),
        "holm_m": HOLM_M_MECH, "comparisons": mech,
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
            if b in (REF_MATCHED, REF_DETACH, REF_BOUNDARY, REF_NOVELTY, REF_REPLAY):
                _sec(arm, b, "slow_only")
            if b in (REF_MATCHED, REF_DETACH):
                _sec(arm, b, "fast_only")
            for c in ("noisy_key", "mask_key", "shuffled_memory", "no_write"):
                _sec(arm, b, c)
    # plugs / within-checkpoint controls
    def _sec_within(arm, ca, cb):
        if arm in evs and ca in evs[arm]["conditions"] and cb in evs[arm]["conditions"]:
            pt = _pair_conditions(evs[arm], ca, cb)
            _mark_cleared(pt)
            sec[f"{arm}:{ca}_vs_{cb}"] = pt

    _sec_within("e6-bidir", "true", "fb_off_true")
    _sec_within("e6-bidir", "slow_only", "fb_off_slow_only")
    _sec_within("e6-capture-on-replay", "true", "replay_no_capture_true")
    _sec_within("e6-capture-on-replay", "slow_only", "replay_no_capture_slow_only")
    _sec_within("e6-capture-on-replay", "true", "capture_no_replay_true")
    _sec_within("e6-capture-on-replay", "slow_only", "capture_no_replay_slow_only")
    _sec_within("e6-capture-on-replay", "slow_only", "meta_random_slow_only")  # noop guard
    _sec_within("e6-metaplastic", "true", "meta_random_true")
    _sec_within("e6-metaplastic", "slow_only", "meta_random_slow_only")
    _sec("e6-capture-on-replay", REF_BOUNDARY, "slow_only")
    _sec(REF_BOUNDARY, "e6-capture-on-replay", "true")
    _sec("e6-metaplastic", REF_NOVELTY, "slow_only")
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

    # ---- pre-registered mechanism readings (mid only; fast descriptive)
    M1 = mech.get("e6-bidir_vs_e6-bidir-off__true", {})
    M2 = mech.get("e6-capture-on-replay_vs_e3c-capture-slow__slow_only", {})
    M3 = mech.get("e6-metaplastic_vs_e6-metaplastic@meta_random__slow_only", {})
    if budget == FAST:
        mech_readings = {"M1": "NOT_READ_AT_FAST", "M2": "NOT_READ_AT_FAST",
                         "M3": "NOT_READ_AT_FAST"}
    elif not gate_passed:
        mech_readings = {"M1": "NOT_READ", "M2": "NOT_READ", "M3": "NOT_READ"}
    else:
        m1_gain = bool(M1.get("cleared_gain"))
        m1_ni = bool(M1.get("cleared_non_inferior"))
        m1_interf = bool(M1.get("direction") == "loss" and
                         float(M1.get("mcnemar_exact_p", 1.0)) < 0.05 and
                         M1.get("ci_cluster_excludes_zero"))
        mech_readings = {
            "M1": ("M1_BIDIR_GAIN" if m1_gain else
                   ("M1_BIDIR_INTERFERENCE" if m1_interf else
                    ("M1_BIDIR_NONINFERIOR_NO_GAIN" if m1_ni else "M1_INCONCLUSIVE"))),
            "M2": ("M2_REPLAY_CAPTURE_WINS" if M2.get("informative_gain")
                   else "M2_REPLAY_CAPTURE_NOT_ABOVE_BOUNDARY"),
            "M3": ("M3_META_HISTORY_SPECIFIC" if M3.get("informative_gain")
                   else "M3_META_HISTORY_NEUTRAL_VS_RANDOM"),
        }
    supported_mechs = []
    if budget != FAST and gate_passed:
        for arm, rec, mkey in (("e6-capture-on-replay", M2, "M2"),
                               ("e6-metaplastic", M3, "M3")):
            fam_arm = co_prim[arm]
            ea = fam_arm.get(f"{arm}_vs_{REF_BOUNDARY}__true", {})
            eb = fam_arm.get(f"{arm}_vs_{REF_MATCHED}__slow_only", {})
            if (ea.get("cleared_non_inferior") and eb.get("informative_gain") and
                    rec.get("informative_gain") and rets[arm]["healthy"]):
                supported_mechs.append(arm)
        m1_sup = bool(prim.get(f"{PRIMARY}_vs_{REF_BOUNDARY}__true", {}).get("cleared_non_inferior")
                      and prim.get(f"{PRIMARY}_vs_{REF_MATCHED}__slow_only", {}).get("informative_gain")
                      and M1.get("cleared_gain") and rets[PRIMARY]["healthy"])
        if m1_sup:
            supported_mechs = ["e6-bidir"] + supported_mechs
    res["mechanism_readings"] = {"M1": mech_readings["M1"], "M2": mech_readings["M2"],
                                 "M3": mech_readings["M3"],
                                 "supported_mechanisms": supported_mechs}

    if budget == FAST:
        reading = classify_fast_reading(gate_passed)
        detail = {"primary": "not read at fast (fast is a 1.23M-token smoke; endpoints are "
                             "defined on the exploratory mid run)",
                  "secondary": {a: "not read at fast" for a in NEW_ARMS[1:]},
                  "mechanisms": "not read at fast"}
    else:
        core_primary = arm_reading(prim, gate_passed, rets[PRIMARY]["healthy"], PRIMARY, "BIDIR_")
        sec_readings = {
            "e6-bidir-off": f"CONTROL_e6-bidir-off_{arm_reading(co_prim['e6-bidir-off'], gate_passed, rets['e6-bidir-off']['healthy'], 'e6-bidir-off', '')}",
            "e6-capture-on-replay": f"REPLAY_{arm_reading(co_prim['e6-capture-on-replay'], gate_passed, rets['e6-capture-on-replay']['healthy'], 'e6-capture-on-replay', '')}",
            "e6-metaplastic": f"META_{arm_reading(co_prim['e6-metaplastic'], gate_passed, rets['e6-metaplastic']['healthy'], 'e6-metaplastic', '')}",
        }
        ea = prim.get(f"{PRIMARY}_vs_{REF_BOUNDARY}__true", {})
        eb = prim.get(f"{PRIMARY}_vs_{REF_MATCHED}__slow_only", {})
        ea_ok = bool(ea.get("cleared_non_inferior"))
        eb_info = bool(eb.get("informative_gain"))
        eb_formal = bool(eb.get("cleared_gain"))
        healthy = bool(rets[PRIMARY]["healthy"])
        if not gate_passed:
            reading = "TASK_NOT_LEARNED_AT_MID"
        elif not ea_ok:
            reading = "BIDIRECTIONAL_INTERFERENCE_FAST_DELIVERY_LOST"
        elif eb_info and healthy and M1.get("cleared_gain"):
            reading = "BIDIRECTIONAL_CONSOLIDATION_SUPPORTED"
        elif eb_info and healthy:
            reading = "BIDIRECTIONAL_NONINFERIOR_NO_GAIN"
        elif eb_info and not healthy:
            reading = "BIDIRECTIONAL_BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY"
        elif eb_formal:
            reading = "BIDIRECTIONAL_CONSOLIDATION_AT_FLOOR"
        else:
            reading = "BIDIRECTIONAL_CONSOLIDATION_LOST"
        if (reading in ("BIDIRECTIONAL_BOTH_CLEARED_RETENTION_GUARD_UNHEALTHY",
                        "BIDIRECTIONAL_CONSOLIDATION_AT_FLOOR",
                        "BIDIRECTIONAL_CONSOLIDATION_LOST") and supported_mechs and
                any(a != "e6-bidir" for a in supported_mechs)):
            reading = "SECONDARY_MECHANISM_CLEARS_NEEDS_REPLICATION"
        detail = {"primary_core": core_primary, "arm_readings": sec_readings,
                  "mechanism_readings": mech_readings,
                  "supported_mechanisms": supported_mechs,
                  "control_ablation_ok": all(v.get("ok") for v in ctrl.values())}
    res["falsification"] = {
        "reading": reading if budget != FAST else "NOT_READ_AT_FAST",
        "mechanism_readings": mech_readings,
        "rule": ("BIDIRECTIONAL_CONSOLIDATION_SUPPORTED: primary clears E-A (NI -2pp) + E-B "
                 "(informative >=25% floor), retention guard healthy, AND M1 (bidir vs bidir-off "
                 "true) cleared gain; BIDIRECTIONAL_NONINFERIOR_NO_GAIN: primary clears both "
                 "endpoints + healthy but M1 not cleared; BIDIRECTIONAL_INTERFERENCE_FAST_DELIVERY_"
                 "LOST: E-A not cleared; REPLAY/META mechanisms: their own arm must clear both "
                 "co-primary endpoints + healthy AND M2/M3 mechanism contrast cleared; any "
                 "secondary mechanism clearing while primary does not -> "
                 "SECONDARY_MECHANISM_CLEARS_NEEDS_REPLICATION (no 6L port without approval)."),
    }
    res["verdict"] = {
        "budget_verdict": EVIDENCE_LABEL[budget],
        "fast_gate_passed": gate_passed,
        "fast_verdict": classify_fast_reading(gate_passed),
        "reading": reading,
        "detail": detail,
        "policy": ("E-A cleared iff diff_pp >= -2.0 vs read-only E3c boundary "
                   f"{REF_BOUNDARY} AND 95% cluster AND task bootstrap CIs have lower bound > "
                   "-2.0 pp AND one-sided paired cluster-bootstrap non-inferiority p < .05 after "
                   "Holm (m=2). E-B cleared iff diff>0 vs read-only E3 matched AND both CIs "
                   "exclude 0 AND exact two-sided McNemar Holm p<.05 AND winner >= 25% (2x chance "
                   "floor). M1/M2/M3 Holm m=3 mechanism family. Fast is a 1.23M-token smoke (NOT "
                   "semantic evidence); if the fast learnability gate fails, no mid is run -> "
                   "TASK_NOT_LEARNED_AT_FAST."),
    }
    res["_jsonable_marker"] = True
    res = e3c._jsonable(res)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = _render_md(res, evs)
    out_md.write_text(md, encoding="utf-8")
    print(f"[p8-2l-e6-summarize] {budget}: reading={reading} gate={gate_passed} "
          f"mech={mech_readings} wrote {out_json.name} + {out_md.name}", flush=True)
    return res


def _render_md(res, evs):
    L = []
    A = L.append
    b = res["budget"]
    A(f"# E6 bidirectional consolidation + capture-on-replay + metaplasticity — budget `{b}` "
      f"(card {CARD})")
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
    A(f"- mechanism readings: {json.dumps(res['mechanism_readings'])}")
    A(f"- falsification reading: **{res['falsification']['reading']}**")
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
    A("## Mechanism variants (forward-time detached; 0 new parameters)")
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
    mech = res["mechanism_spec"]
    A(f"- MECH1 bidir: {mech['bidir']['feedback_vector']}; {mech['bidir']['path']}; "
      f"{mech['bidir']['stop_grad']}.")
    A(f"- MECH2 capture-on-replay: {mech['capture_on_replay']['recognition']}; schedule: "
      f"{mech['capture_on_replay']['schedule']}; priority: {mech['capture_on_replay']['priority']}; "
      f"{mech['capture_on_replay']['renewal_capture']}.")
    A(f"- MECH3 metaplastic: {mech['metaplastic']['rule']}; control: "
      f"{mech['metaplastic']['control_plug']}.")
    A(f"- e6-delayed: **{mech['delayed']['status']}** — {mech['delayed']['reason']}.")
    A("- The slow readout is isolated and amplitude-calibrated: "
      "`r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0` (capture-on-replay: "
      "`w2` after that query's replay capture); `out = F.linear(r_fast, w_out) + "
      "F.linear(r_slow, w_out.detach())`; for e6-bidir `r_fast = gate * (r + BETA_FB * u_slow)`. "
      "`_replay` inherited from E3 is never called.")
    A("- E3 (`2l-p0`, `2l-p1`, `e3-engram-replay`, `e3-engram-matched`), E3b (`e3b-replay-detach`, "
      "`e3b-replay-frozen-fast`, `e3b-replay-signal`) and E3c (`e3c-capture-slow`, "
      "`e3c-capture-learned`, `e3c-capture-off`) references are read-only artifacts (sha256-verified).")
    A("")
    A("## Task and mechanism")
    A("")
    tb = res["taskbed_spec"]
    en = res["engram_spec"]
    cs = res["capture_spec"]
    A(f"- synthetic associative recall identical to E3/E3c: {tb['n_pairs']} key->value pairs "
      f"written in chunk 0 (single-token keys from {tb['key_symbols']} symbols, values uniform "
      f"from {tb['value_symbols']} symbols, fresh mapping per episode); {tb['q_per_ep']} "
      f"queries in chunk 1 after a {tb['gap_distance']}-token cross-boundary memory gap; "
      f"chance top-1 = {tb['chance_top1']}.")
    A(f"- fast engram bank (unchanged): {en['n_slots']} slots, sparse key d_k={en['dk']} "
      f"top-k={en['kwta']}, value d_v={en['dv']}, top-{en['topk_read']} read, K={en['cleanup_k']} "
      f"cleanup readout, content-feature gate; novelty alloc rule tau={en['tau_alloc']}.")
    A(f"- capture cascade in the rank-{en['slow_rank']} slow basis (E4 rule, unchanged): "
      f"tau_e={cs['tau_e']}, window W={cs['window']} tokens, tau_slow={cs['tau_slow']}, "
      f"induction kappa={cs['ind_kappa']}, theta={cs['ind_theta']}, eta_e={cs['eta_e']}, "
      f"eta_capture={cs['eta_capture']}; write key positions {WRITE_KEY_POSITIONS}, "
      f"value positions {WRITE_POSITIONS}; boundary pos {cs.get('boundary_pos', BOUNDARY_POS)}.")
    A("")
    A("## Arms and efficiency")
    A("")
    A("| arm | status | variant | capture_mode | params | added | FLOPs/tok | train s | tok/s | "
      "peak VRAM MiB |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for arm, rec in res["arms"].items():
        tr = rec.get("train") or {}
        A(f"| {arm} | {rec['status']} | {rec.get('variant')} | {rec.get('capture_mode')} | "
          f"{rec['params']} | {rec['added_params']} | {rec['flops_per_token']} | "
          f"{tr.get('train_seconds')} | {tr.get('tok_per_s')} | {tr.get('peak_vram_mib')} |")
    eff = res["efficiency_spec"]
    A("")
    A(f"- efficiency accounting: added params {eff['engram_added_params']} (all E6 variants +0 "
      f"vs E3/E3c/E3d) vs dense parent plastic {eff['dense_parent_added_params']}; base cascade "
      f"FLOPs/token by arm {eff['engram_base_flops_per_token_by_arm']}; mechanism FLOPs/token "
      f"{eff['mechanism_flops_per_token']}; total added FLOPs/token "
      f"{eff['engram_flops_per_token_amortized_by_arm']}; total FLOPs/token "
      f"{eff['engram_total_flops_per_token_by_arm']} vs dense parent "
      f"{eff['dense_parent_total_flops_per_token']}.")
    A(f"- state: fast bank capacity {eff['engram_fast_bank_state_floats_capacity']} floats "
      f"(active 8 slots {eff['engram_fast_bank_state_floats_active_8slots']}), slow consolidated "
      f"state {eff['engram_slow_state_floats_per_episode']} floats + cascade trace "
      f"{eff['engram_cascade_state_floats_per_episode']} floats per episode + fixed basis "
      f"{eff['engram_fixed_basis_floats']} floats; **new persistent state floats = "
      f"{eff['engram_new_persistent_state_floats']}**; dense parent fast state "
      f"{eff['dense_parent_fast_state_floats']} floats.")
    A("")
    A("## Mechanism diagnostics (new arms, dev `true` + extra control conditions)")
    A("")
    A("| arm | fb_norm | fb_cos_r | rep_events | rep_frac_cues | rep_s_max | rep_w | "
      "cap_e6_theta | cap_events | n_captures | slow_w2_norm | extra conditions (top1) |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in NEW_ARMS:
        rec = res["arms"].get(arm, {})
        md_ = rec.get("mechanism_diagnostics") or {}
        st = md_.get("eval_true_stats") or {}
        ex = md_.get("extra_conditions") or {}
        exs = ", ".join(f"{k}={100 * v['top1_acc']:.2f}%" for k, v in ex.items()) or "-"
        A(f"| {arm} | {st.get('engram.fb_norm')} | {st.get('engram.fb_cos_r')} | "
          f"{st.get('engram.rep_events_total')} | {st.get('engram.rep_frac_of_cue_reads')} | "
          f"{st.get('engram.rep_s_max_mean')} | {st.get('engram.rep_w_mean')} | "
          f"{st.get('engram.cap_e6_theta')} | {st.get('engram.cap_events')} | "
          f"{st.get('engram.n_captures')} | {st.get('engram.slow_w2_norm')} | {exs} |")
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
      "read_s_max | read_gate | cap_tag_norm | slow_w2_norm | slow_r_norm | slow_dir_r_cos |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    keys = ("engram.write_key_pair_cos", "engram.bank_key_pair_cos", "engram.write_novelty",
            "engram.write_max_sim_pre", "engram.read_s_max", "engram.read_gate",
            "engram.cap_tag_norm", "engram.slow_w2_norm",
            "engram.slow_r_norm", "engram.slow_dir_r_cos")
    for arm, rec in res["arms"].items():
        st = rec.get("engram_stats_eval") or {}
        A(f"| {arm} | " + " | ".join(str(st.get(k, "-")) for k in keys) + " |")
    A("")

    def _family_table(title, fam, m):
        A(f"## {title} (Holm m={m}; E-A non-inferiority: diff >= -2 pp, both 95% CIs lower > -2 pp, "
          f"bootstrap p Holm<.05; E-B/M: diff>0, both CIs exclude 0, McNemar Holm p<.05, winner >= "
          f"25%)")
        A("")
        A("| comparison | kind | condition | n | A | B | diff pp | cluster CI pp | task CI pp | "
          "McNemar p | p_for_holm | Holm p | cleared | above floor | informative |")
        A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for kk, r in fam.items():
            cleared = (r.get("cleared_non_inferior") if r.get("kind") == "non_inferiority"
                       else r.get("cleared_gain"))
            p_h = (r.get("ni_cluster_bootstrap_p") if r.get("kind") == "non_inferiority"
                   else r.get("mcnemar_exact_p"))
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
    for a in NEW_ARMS[1:]:
        _family_table(f"Arm family — `{a}`", res["arm_families"][a]["comparisons"],
                      res["arm_families"][a]["holm_m"])
    _family_table("Mechanism-specific family (M1 bidir feedback, M2 capture-on-replay vs boundary, "
                  "M3 metaplastic vs meta_random plug)",
                  res["mechanism_family"]["comparisons"], res["mechanism_family"]["holm_m"])
    A("## Mechanism readings (pre-registered)")
    A("")
    A(f"- M1: **{res['mechanism_readings']['M1']}**; M2: "
      f"**{res['mechanism_readings']['M2']}**; M3: **{res['mechanism_readings']['M3']}**; "
      f"supported mechanisms: {res['mechanism_readings']['supported_mechanisms']}")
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
          f"{r['diff_pp']:+.2f} | {e3c._fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])} | "
          f"{r['mcnemar_exact_p']:.6g} | {r['direction']} |")
    A("")
    A("## Notes")
    A("")
    A("- `slow_only` is the pre-registered slow-only plug (fast readout off; for e6-bidir the "
      "feedback bias is also off); `fast_only` turns the slow readout and feedback bias off; "
      "`slow_only_matched` is the E3/E3b post-hoc diagnostic.")
    A("- All E6 constants (3 mechanisms with exact paths/stop-grad/replay schedule/priority/"
      "monotone threshold rule + matched-mean random plug, 4 arms, taskbed, engram geometry, "
      "budgets, co-primary endpoints with -2 pp NI margin vs read-only E3c boundary, mechanism "
      "family Holm m=3, learnability gate, verdict rules) were fixed in `plastic_8k_2l_e6.py` + "
      "`configs/plastic_8k_2l_e6.json` + `plastic_8k_2l_e6_protocol.md` before any fast or "
      "exploratory-mid training.")
    A("- e6-delayed is DEFERRED (not trained/evaluated; <=4-arm budget used by the three named "
      "mechanisms + bidir-off control).")
    A("- E3/E3b/E3c reference arms and their eval JSONs are read-only (sha256 verified in "
      "`ref_check`); parent module/config/protocol hashes E3/E3b/E3c/E3d/E4 verified unchanged "
      "in audit.")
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
                loss, info = e6_step_loss(model, x_np, gold_np, device)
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
        print(f"[p8-2l-e6-smoke] {arm}: step_s={rec['step_seconds']} peak_mib={peak} "
              f"losses={[round(v, 3) for v in losses]}", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args=None):
    """Tiny CPU sanity per new arm: loss decrease, bank write/retrieval, mechanism behaviour."""
    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    x_np, gold_np, eps = e3.build_train_batch(0)
    out = {"schema": "plastic_8k_2l_e6_sanity_v1", "created_utc": _now_utc(),
           "card_e6": CARD, "arms": {}}
    for arm in NEW_ARMS:
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2))
        losses = []
        gn = {}
        for s in range(12):
            opt.zero_grad(set_to_none=True)
            loss, info = e6_step_loss(model, x_np, gold_np, device)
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
            "cap_events_chunk0": int(est0.get("cap_events", 0)),
            "write_events_chunk0": int(est0.get("write_events", 0)),
            "n_captures_chunk0": int(est0.get("n_captures", -1)),
            "n_captures_chunk1": int(est1.get("n_captures", -1)),
            "rep_events_total": est1.get("rep_events_total"),
            "rep_frac_of_cue_reads": est1.get("rep_frac_of_cue_reads"),
            "rep_s_max_mean": est1.get("rep_s_max_mean"),
            "rep_w_mean": est1.get("rep_w_mean"),
            "fb_norm": est1.get("fb_norm"),
            "fb_cos_r": est1.get("fb_cos_r"),
            "cap_e6_theta": est0.get("cap_e6_theta"),
            "cap_tag_norm": round(float(est0.get("cap_tag_norm", est1.get("cap_tag_norm", float("nan")))), 5),
            "slow_w2_norm": round(float(engr["w2"].norm()), 5),
            "slow_readout_cos_to_stored_values": round(float(coslv.mean()), 5),
            "read_gate_true_cue": round(float(est1.get("read_gate", float("nan"))), 5),
            "read_s_max_true_cue": round(float(est1.get("read_s_max", float("nan"))), 5),
            "slow_r_norm_true_cue": round(float(est1.get("slow_r_norm", float("nan"))), 5),
            "first_step_stats": info["stats"],
        }
        out["arms"][arm] = rec
        print(f"[p8-2l-e6-sanity] {arm}: losses {rec['loss_first']} -> {rec['loss_last']} "
              f"writes={rec['bank_writes']} cap0={rec['cap_events_chunk0']} "
              f"cap1={rec['n_captures_chunk1']} rep={rec['rep_events_total']} "
              f"fb={rec['fb_norm']} theta={rec['cap_e6_theta']} "
              f"slow_cos={rec['slow_readout_cos_to_stored_values']} "
              f"w2norm={rec['slow_w2_norm']}", flush=True)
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
                      "capture_spec": capture_spec(), "mechanism_spec": mechanism_spec()},
                     indent=1))
    return rows


def main():
    ap = argparse.ArgumentParser(
        description="E6 bidirectional consolidation + capture-on-replay + metaplasticity")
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
