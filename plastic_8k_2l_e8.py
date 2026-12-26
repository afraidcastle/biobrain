"""plastic_8k_2l_e8.py — E8: 2L/8k language test of the E3c capture-gated engram recipe
under the repaired objective lambda_ep = 0.01 (card t_9baf70e6).

Isolated add-on over READ-ONLY parents: `plastic_8k.py` (t_b68d52d0), `plastic_8k_2l.py`
(t_247094ac; 2L/8k language harness, frozen 2L language stream, frozen 8k dev ruler v1),
`plastic_8k_2l_e3.py` (t_ae000ebd; sparse engram bank geometry), `plastic_8k_2l_e3c.py`
(t_c4f1e540; capture-gated slow consolidation + isolated unit-amplitude slow readout),
`plastic_8k_obj.py` (t_14581379; repaired objective lambda_ep = 0.01 convention),
`plastic_8k_2l_e7.py` (t_ddb5987a; isolated-card conventions). Parents are imported READ-ONLY
and never modified. Pre-registered in `plastic_8k_2l_e8_protocol.md` +
`configs/plastic_8k_2l_e8.json` BEFORE any fast or full training/evaluation.

What E8 tests
-------------
E3c (2L synthetic associative recall, b1be983) showed `CAPTURE_SEPARATION_SUPPORTED`: a sparse
content-addressed engram bank (32 slots, d_k 512 k-WTA 16, d_v 64, top-2 read, K=3 cleanup,
content gate) plus an E4-style tag/capture cascade transferring a rank-16 slow adapter w2 at a
write->read episode boundary, read out through a fully stop-gradient, unit-amplitude isolated
slow readout (0 new parameters, +280,106 added params over plain 2l-p0). E8 is the controlled
2L/8k **language** test of that recipe on the frozen 2L language stream under the repaired
objective `loss = CE_ntp + 0.01 * CE_episodes` (the 6L objective repair restored BPB
2.099 -> 1.475 at lambda_ep = 0.01), BEFORE any 6L/8k port. It is a mechanism / language-port
candidate test, NOT scaling evidence.

Arms (4 new; identical frozen data/order/seed 20261224/budget/objective lambda_ep = 0.01):
  e8-capture       (PRIMARY)  plain 2L/8k skeleton + E3c sparse engram bank + boundary
                              capture-gated slow readout (7,066,922 params, +280,106 added)
  e8-capture-off   (CONTROL)  identical bank/cascade/readout plumbing, capture transfer
                              ablated (S_t = 0 -> w2 bitwise zero -> slow readout zero)
  e8-p0-obj001     (PLAIN)    plain 2L/8k p0 (6,786,816 params, +0) with lambda_ep = 0.01
  e8-p1-obj001     (DENSE)    dense bio fast-weight fill parent 2l-p1 (7,574,800 params,
                              +787,984 added >= bank's +280,106: conservative parameter-match
                              upper bound / dense plastic parent) with lambda_ep = 0.01

Language mapping of the E3c engram (pre-registered; see protocol):
  * every vocab token is both key content and value content (E3's reserved key/value symbol
    classes generalised to the full vocabulary;
  * read at every token position t: q_t = encode_key(ids_t) (E3 encode_key unchanged);
  * write event at every position t = 1..T-1 of a 256-token chunk (no wrap across the chunk
    boundary): stored key = encode_key(ids_{t-1}) (the preceding token), stored value =
    encode_value(ids_t) (the current token; E3 encode_value unchanged) -- the exact E3
    "value token preceded by key token" content trigger with class = full vocab;
  * read strictly before write at the same position (causal online semantics);
  * bank geometry/rules unchanged: N=32, d_k=512 top-k 16 softplus+L2, d_v=64 L2, top-2 read,
    temp 0.1, K=3 cleanup, content gate on (s_max, margin, s_max*occ_frac)*occ_has, w_out
    64->384, novelty allocation tau_alloc=0.5 (first free slot), repeat-key overwrite. The
    E3 low-utility eviction branch (never fired in E3's 8-write episodes) is pre-registered
    as DROP in the dense stream (novel key + no free slot -> write dropped, no eviction);
  * capture-gated slow system identical to E3c primary: boundary capture at the first token
    of a chunk after a chunk with writes (chunk boundaries 256/512/768 of a 1,024-token
    episode); E4 cascade constants unchanged (tau_e 4, W 256, tau_slow 4096, kappa 4,
    theta 0.25, eta_e = eta_capture = 1.0); w2 <- w2*exp(-dt/tau_slow) + S_t*tau_now; tag
    consumed; all cascade tensors detached; zero replay CE gradient to fast keys;
  * isolated unit-amplitude slow readout identical to E3c:
    r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2.detach()) * 1.0;
    out = w_out(r_fast) + w_out.detach()(r_slow)  (slow term sends ZERO parameter gradient).

Objective (all 4 arms): loss = CE_ntp(8 frozen windows x 256 = 2,048 targets) +
0.01 * CE_episodes(<= 6 scored literal gold tokens/step), identical frozen literal-only
episode plan `runs/gs8k_dev/episodes.npz`/windows, token mix 4,096 tokens/step unchanged.

Budgets: fast 300 steps x 4,096 = 1,228,800 tokens (pre-registered local gate; label
FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE); full 34,179 steps x 4,096 = 139,997,184 tokens per
arm (pre-registered single-seed pilot; resumable 250-step checkpoints; isolated snapshot;
runs ONLY on a rented cheaper (8 GB) GPU operated by the user via `rental_e8_run.sh` +
`dist/e8_rental_bundle.tgz`; the worker never rents). Local: CPU tests + fast gate only
(slices <= 150 s, no local full run).

Subcommands
  dump-config   write configs/plastic_8k_2l_e8.json
  layout        analytic params / FLOPs / state table
  sanity        tiny CPU loss/gradient/capture/objective checks -> runs/plastic_8k_2l_e8/sanity.json
  probe         no-state predictability probe on eval-only frozen episodes -> probe_e8.json
  audit         frozen assets, parents, params/init, gradient-path, capture invariance,
                language-mechanism, objective and trajectory audits -> audit_2l_e8.json
  snapshot-full write isolated full-budget snapshot (hashes + code copy)
  train         --arm <arm> --budget fast|full [--resume] [--max-seconds S] [--max-steps N]
  val           --arm <arm> --budget ...
  eval          --arm <arm> --budget ... [--plug ...]
  summarize     --budget fast|full -> plastic_8k_2l_e8_results_<budget>.{json,md}
  smoke         4-step GPU smoke per arm (timing/VRAM) -> runs/plastic_8k_2l_e8/smoke/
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
import plastic_8k_2l_e3 as e3  # noqa: E402
import plastic_8k_2l_e3c as e3c  # noqa: E402
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- identity / paths
CARD = "t_9baf70e6"
PARENT_E3_CARD = e3.CARD            # t_ae000ebd
PARENT_E3C_CARD = e3c.CARD          # t_c4f1e540
PARENT_2L_CARD = m2.CARD_2L         # t_247094ac
PROTOCOL = "plastic_8k_2l_e8_protocol.md"
MODULE = "plastic_8k_2l_e8.py"

ART = ROOT / "runs" / "plastic_8k_2l_e8"
FAST_DIR = ART / "fast"
FULL_DIR = ART / "full"
FULL_SNAP_DIR = ART / "full_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e8.json"
PROBE_PATH = ART / "probe_e8.json"
LEAK_PATH = ART / "leakage_e8.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e8.json"

# --------------------------------------------------------------------- data / model constants
VOCAB, CTX, D_MODEL, N_LAYERS = p8.VOCAB, p8.CTX, p8.D_MODEL, m2.N_LAYERS
SEED, DATA_SEED = p8.SEED, p8.DATA_SEED          # 20261224
TOKENS_PER_STEP = p8.TOKENS_PER_STEP             # 4,096
NTP_SLOTS, EP_SLOTS, EP_LEN, EP_CHUNKS = p8.NTP_SLOTS, p8.EP_SLOTS, p8.EP_LEN, p8.EP_CHUNKS
NTP_TOKENS_PER_STEP = NTP_SLOTS * CTX            # 2,048
EP_TOKENS_PER_STEP = EP_SLOTS * EP_LEN           # 2,048
assert NTP_TOKENS_PER_STEP + EP_TOKENS_PER_STEP == TOKENS_PER_STEP
D_FF = 1536

# ---- repaired objective (6L objective-repair convention, plastic_8k_obj.py) ----
LAM_EP = 0.01
OBJECTIVE_SPEC = {
    "loss_formula": "CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets) + "
                    "0.01 * CE_episodes(<= 6 scored literal gold tokens per step)",
    "lam_ep": LAM_EP,
    "ntp_windows_per_step": NTP_SLOTS,
    "ntp_targets_per_step": NTP_TOKENS_PER_STEP,
    "episode_stream_tokens_per_step": EP_TOKENS_PER_STEP,
    "tokens_per_step": TOKENS_PER_STEP,
    "episode_stream": "frozen parent literal-only masked-recall plan (runs/gs8k_dev/episodes.npz)",
    "episode_units": "CE_episodes = pooled mean CE over the scored gold tokens of the 2 "
                     "episodes of the step (parent convention, plastic_8k.train_step_loss)",
    "parent_lambda_ref": 1.0,
    "note": "same repaired objective convention as the 6L objective repair (card t_14581379: "
            "obj-ep-0.01, lambda_ep = 0.01 restored 6L p0 BPB 2.099 -> 1.475); all 4 E8 arms "
            "use lambda_ep = 0.01; no lambda_ep = 1.0 arm is newly trained.",
}

# ---- engram geometry (identical to E3/E3c; read from the read-only E3 constants) ----
EN_DK, EN_KWTA, EN_DV = e3.EN_DK, e3.EN_KWTA, e3.EN_DV              # 512, 16, 64
EN_SLOTS, EN_TOPK_READ, EN_TEMP, EN_CLEANUP_K = (e3.EN_SLOTS, e3.EN_TOPK_READ, e3.EN_TEMP,
                                                 e3.EN_CLEANUP_K)  # 32, 2, 0.1, 3
EN_GATE_HIDDEN, EN_SLOW_RANK = e3.EN_GATE_HIDDEN, e3.EN_SLOW_RANK  # 8, 16
EN_W1_STD, EN_TAU_ALLOC, EN_TAU_OVERWRITE = e3.EN_W1_STD, e3.EN_TAU_ALLOC, e3.EN_TAU_OVERWRITE
SLOW_SCALE_INIT = e3.SLOW_SCALE_INIT                                 # 0.1

# ---- capture cascade constants (E3c primary; unchanged) ----
CS_TAU_E = e3c.CS_TAU_E                  # 4.0
CS_WINDOW = e3c.CS_WINDOW                # 256.0 (= CTX)
CS_TAU_SLOW = e3c.CS_TAU_SLOW            # 4096.0
CS_IND_KAPPA = e3c.CS_IND_KAPPA          # 4.0
CS_IND_THETA = e3c.CS_IND_THETA          # 0.25
CS_ETA_E = e3c.CS_ETA_E                  # 1.0
CS_ETA_CAPTURE = e3c.CS_ETA_CAPTURE      # 1.0
CS_NOV_THRESHOLD = e3c.CS_NOV_THRESHOLD  # 0.5
SLOW_READ_AMP = e3c.SLOW_READ_AMP        # 1.0
BOUNDARY_POS = CTX                       # 256: first token of a chunk after one with writes

# write/read mapping constants (language mapping)
WRITE_START_LOCAL = 1                    # local pos 0 never writes (no cross-chunk wrap)
READ_AT_ALL_POSITIONS = True
READ_BEFORE_WRITE = True


def mapping_spec() -> dict:
    return {
        "kind": "dense language bigram-engram mapping (E3 key/value symbol classes -> full vocab)",
        "placement": "side-path after both transformer blocks, before ln_f (exact E3/E3c placement)",
        "key_encoder": "E3 encode_key unchanged: ln_k(emb(ids)) -> w_k -> softplus -> k-WTA 16 "
                       "over d_k 512 -> L2 (token-embedding content address)",
        "value_encoder": "E3 encode_value unchanged: ln_v(emb(ids)) -> w_v -> L2 over d_v 64",
        "read_positions": "every token position t = 0..T-1 of every chunk",
        "read_query": "q_t = encode_key(ids_t)",
        "write_event": "every local position t = 1..T-1 of each 256-token chunk (255 writes per "
                       "chunk, 1,020 per 1,024-token episode; no write at local pos 0, no "
                       "cross-chunk wrap): stored key = encode_key(ids_{t-1}), stored value = "
                       "encode_value(ids_t); exact E3 'value token preceded by key token' rule "
                       "with key/value content class = the full vocabulary",
        "write_read_order": "read strictly before write at the same position (the read at "
                            "position t sees the bank after writes at positions < t; strictly "
                            "causal online streaming)",
        "bank": {"n_slots": EN_SLOTS, "dk": EN_DK, "kwta": EN_KWTA, "dv": EN_DV,
                 "topk_read": EN_TOPK_READ, "temp": EN_TEMP, "cleanup_k": EN_CLEANUP_K,
                 "content_gate": "gate_mlp(3->8->1) sigmoid on (s_max, margin, s_max*occ_frac) "
                                 "x occ_has",
                 "tau_alloc": EN_TAU_ALLOC,
                 "alloc_rule": "novel key (max_sim < tau_alloc) -> first free slot; repeated "
                               "key (max_sim >= tau_alloc) -> overwrite the most similar slot",
                 "overflow_branch": "novel key with no free slot -> write DROPPED (no eviction; "
                                    "n_dropped counted). Pre-registered dense-stream adaptation "
                                    "of the E3 low-utility-eviction branch, which never fired "
                                    "in E3's 8-write episodes; under dense streaming the E3 "
                                    "write-time-novelty utility would evict repeated keys, so "
                                    "the unexercised branch is fixed to drop.",
                 "keys_stop_gradient": "bank keys written from detached key codes (E3 rule)",
                 "values_gradient": "bank values keep the write graph (E3/E3c rule: ln_v/w_v "
                                    "receive gradient through fast reads; optional "
                                    "flags['write_detach'] detaches for audit/diagnostics)"},
        "capture": {"mode": "boundary (E3c primary)",
                    "event": "first forward call after a chunk with writes = first token of the "
                             "next chunk of the same 1,024-token episode (global pos 256, 512, "
                             "768; 3 captures per episode; dense writes end at local pos 255 -> "
                             "boundary lag 1 token, tag decay exp(-1/256) = 0.9961)",
                    "signal": "S_t = 1 at the boundary event",
                    "cascade": "E4 rule, E3c constants unchanged: write event updates "
                               "eligibility e <- e*exp(-dt/4) + (k@W1 outer v) and "
                               "soft-threshold tag tau <- tau*exp(-dt/256) + g_ind, "
                               "g_ind = e*sigmoid(4*(|e|-0.25)); at capture "
                               "w2 <- w2*exp(-dt/4096) + 1.0*tau_now, tau <- 0",
                    "all_detached": True,
                    "replay_used": False},
        "slow_readout": "E3c unchanged: r_slow = gate.detach() * normalize((q.detach() @ W1) @ "
                        "w2.detach()) * 1.0; out = w_out(r_fast) + w_out.detach()(r_slow); zero "
                        "CE parameter gradient from the slow term",
        "capture_off_control": "identical bank/cascade/readout plumbing, boundary transfer "
                               "ablated (S_t = 0) -> w2 stays bitwise zero; slow readout zero",
    }


# ---- arms / plugs ----
PRIMARY = "e8-capture"
CAPTURE_OFF = "e8-capture-off"
PLAIN = "e8-p0-obj001"
DENSE = "e8-p1-obj001"
ARMS = (PRIMARY, CAPTURE_OFF, PLAIN, DENSE)
NEW_ARMS = ARMS
ENGRAM_ARMS = (PRIMARY, CAPTURE_OFF)
OLD_REFS = ("2l-p0", "2l-p1")          # read-only old 2L lambda_ep=1.0 fast references
PLAIN_REF = "2l-p0"
DENSE_REF = "2l-p1"

ARM_SPECS = {
    PRIMARY: {"kind": "engram", "variant": "capture_slow", "capture_mode": "boundary",
              "d_ff": D_FF, "base": PLAIN_REF, "role": "PRIMARY confirmatory candidate",
              "params": 7066922, "added_params": 280106},
    CAPTURE_OFF: {"kind": "engram", "variant": "capture_off", "capture_mode": "off",
                  "d_ff": D_FF, "base": PLAIN_REF, "role": "CONTROL (capture-transfer ablation)",
                  "params": 7066922, "added_params": 280106},
    PLAIN: {"kind": "none", "variant": None, "capture_mode": None,
            "d_ff": D_FF, "base": PLAIN_REF, "role": "PLAIN language baseline (required)",
            "params": 6786816, "added_params": 0},
    DENSE: {"kind": "bio", "variant": None, "capture_mode": None,
            "d_ff": D_FF, "base": DENSE_REF, "role": "DENSE plastic parent / conservative "
            "parameter-match upper bound for the bank's +280,106 added params",
            "params": 7574800, "added_params": 787984},
}

PLUGS = {
    PRIMARY: ("slow_off", "fast_off", "gateoff", "stateoff"),
    CAPTURE_OFF: ("fast_off", "gateoff", "stateoff"),
    PLAIN: (),
    DENSE: ("gateoff", "gate1", "stateoff", "randomwrite"),
}
PLUG_DESCRIPTION = {
    "slow_off": "slow readout forced to zero (fast bank readout only)",
    "fast_off": "fast readout forced to zero (slow readout only; isolates the capture slow path)",
    "gateoff": "engram content gate -> 0 (no fast readout) / bio coincidence gate -> 0 (dense p1)",
    "gate1": "bio coincidence gate -> 1 (dense p1)",
    "stateoff": "streaming state reset to zero at every 256-token chunk boundary",
    "randomwrite": "dense p1: learned gates, v vectors permuted within each chunk",
}

# ---- budgets ----
FAST, FULL, DEFAULT_BUDGET = "fast", "full", "fast"
BUDGETS = {
    FAST: {"steps": 300, "warmup": 30, "val_every": 0, "ckpt_every": 300, "log_every": 25,
           "tokens_total": 300 * TOKENS_PER_STEP},
    FULL: {"steps": 34179, "warmup": 500, "val_every": 2000, "ckpt_every": 250,
           "log_every": 25, "tokens_total": 34179 * TOKENS_PER_STEP},
}
assert BUDGETS[FULL]["tokens_total"] == 139997184
EVIDENCE_LABEL = {
    FAST: ("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens "
           "(0.16-0.18 tok/param, far below Chinchilla); pre-registered fast gate only; NOT "
           "semantic evidence about the capture-gated engram recipe in language."),
    FULL: ("SINGLE-SEED PILOT at the pre-registered ~140M-token budget (34,179 steps x 4,096 = "
           "139,997,184 tokens; 18.5-20.6 tok/param): any positive is "
           "PILOT_POSITIVE_PENDING_REPLICATION and must replicate at seed 20261225 before any "
           "claim; honest negative accepted."),
}

# ---- pre-registered statistics / floors / margins ----
N_BOOT = 4000
HOLM_M_RECALL = 4                  # recall_far family: capture-capture_off, capture-p0,
                                   # capture-p1, capture_off-p0
HOLM_M_LM = 3                      # lm_block BPB family: capture-capture_off, capture-p0,
                                   # capture-p1
HOLM_M_HARM = 3                    # cloze_open / cloze_mc / recall_near vs e8-p0-obj001
RECALL_FAR_FLOOR = 0.05            # informative floor: >= 5% (12/232) span-exact top-1
LANG_NI_MARGIN_BPB = 0.02          # language-health non-inferiority margin (BPB)
LANG_RECOVERY_BPB_MAX = 2.09935    # old 6L lambda=1.0 compromised BPB level (read-only ref)
FAST_BPB_TOL = 0.03                # fast gate: e8-p0-obj001 lm_block BPB <= old 2l-p0 fast +0.03
GATE_OPEN_MIN, GATE_SAT_MAX = 0.05, 0.95

RECALL_COMPARISONS = (
    (PRIMARY, CAPTURE_OFF, "R-A capture vs capture-off (slow-path ablation)"),
    (PRIMARY, PLAIN, "R-B capture vs plain e8-p0-obj001"),
    (PRIMARY, DENSE, "R-C capture vs dense plastic parent e8-p1-obj001 (conservative param upper bound)"),
    (CAPTURE_OFF, PLAIN, "R-D capture-off vs plain e8-p0-obj001 (fast-bank-only effect)"),
)
LM_COMPARISONS = (
    (PRIMARY, CAPTURE_OFF, "L-A capture vs capture-off"),
    (PRIMARY, PLAIN, "L-B capture vs plain e8-p0-obj001"),
    (PRIMARY, DENSE, "L-C capture vs dense plastic parent e8-p1-obj001"),
)

# ---- pre-registered read-only references / parent hashes ----
PARENT_SHA256 = {
    "plastic_8k.py": "953948d33ec0c3cd2af506b88b6f46dbd8e999241f7cc9e4fcbdf42392fd7f5d",
    "plastic_8k_2l.py": "83a9afb26cf677b41fe39b6e4615b528f1cd96097c8d6f8251d85a3c62cdba4d",
    "plastic_8k_2l_e2.py": "f54d41bb0c0fef317dc58ae57f3416e6c29ad8f511eb77cd31dbd1406da7f87b",
    "plastic_8k_2l_e2c.py": "f93609e60e409584b7095b12bd176783a5abb8e5d91ae5dae05a21cce8253b89",
    "plastic_8k_2l_e3.py": "8b9b8994c8ca6fba909fe8cd2d4c4549541c83e16405795b2f679c3d103d0bea",
    "plastic_8k_2l_e3b.py": "a8b5cec06436fd070ac43174d3b32dd2d3a75a55ff4cba7a71d36c2890156774",
    "plastic_8k_2l_e3c.py": "145decf0443e76c4e303adcdb1d0d362f6b1218fed643ea0bb1247adcf06a5cb",
    "plastic_8k_2l_e3d.py": "1c393d9188b4820e7a8ebbacb61275d096af8788a01375767dcfa1842ac052ee",
    "plastic_8k_2l_e4.py": "2081558649cf78879e2cc3262b802da80353c8e381831f3d304ccd81c50f32e5",
    "plastic_8k_2l_e5.py": "1c878442cdc5303d4252f342115ed9fa5dd87ccdf46b968ea746eb9aaaa56368",
    "plastic_8k_2l_e6.py": "b58a493269ffcec442c932f4fb8599f4fd06ce9c29e563d3ddb4eb3760af0ee1",
    "plastic_8k_2l_e7.py": "50412c86908c10d3a0796a278d4f76c371cdac51e107930352e6be3eed89a562",
    "stats_conventions.py": "13e9de137c933ed6cfbcdc2011154c698dd67bb9093ffca523a717eadae901cc",
    "general_semantics.py": "c09fdc3fdd79b2cfb91b70ba889a862f79d81a707b041d5da186ea8f53deeeac",
    "train_cortex.py": "7d7caf249b322eeb819a0713e1c17aa9a6b93599c2da89ec79b29e94dc5884a6",
    "configs/plastic_8k_2l.json": "4f38f6db9dfa9d72e8b3cd65c109ac291f273493b78961ffe5eb6d9efefe1023",
    "configs/plastic_8k_2l_e3.json": "1bf3184caa65c3bae901848d6d733f1ffcd8b5a3d7be14bea29c9eb4fd01571b",
    "configs/plastic_8k_2l_e3b.json": "dc15e2f9188cf46151a4ef78b97d32cb639390e13b88cc1e379fdc12cd5f6c51",
    "configs/plastic_8k_2l_e3c.json": "f93bc27b832cde7d7f352bb6e6583cd1bf29dec1f154cfefbf1c94ee64a9b806",
    "configs/plastic_8k_2l_e7.json": "0b35694f5942cfb52c98a03aebfcc64076b19c0d999d713a019e4aff26a586d0",
    "plastic_8k_2l_protocol.md": "65e183147fba916be3ef05a491056da06d06d1de43f5e08edaa4d036b4f9b078",
    "plastic_8k_2l_e3c_protocol.md": "b515f01ff7986225d52f7c19f623836a9878d7b8105e687c6017dbe8fd4acbe6",
    "plastic_8k_2l_e7_protocol.md": "61654d8531c0694a51316f47d418c1d5acea53d1d4d32016226cc0f339e52f9e",
}
FROZEN_SHA256 = {
    "corpus_v2/v2_8k/train.bin": "e53f54f0a191d613ac806053e10dc1f43237997fab4c77cbceeb2af608ccf8b6",
    "corpus_v2/v2_8k/val.bin": "10b27dbcebdc475838ba850a5b61c97d08a443c8b64cc3a961c3cce0680a58c3",
    "runs/gs8k_dev/windows.json": "52f47a5723260feac67c383f82c1d1f021517107d0f2e714784d3358c4ac24b5",
    "runs/gs8k_dev/episodes.npz": "13b1574cd976305830d6717c714b767195ca15608c83ea669c4ef224350927b3",
    "general_semantics_8k_dev_tasks.jsonl": "013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c",
    "general_semantics_8k_dev_tasks.meta.json": "d83f9afd71c7b9fe05d1b94cbe8bd61a8bd5c759f06761ae1fcb8b03327de507",
    "runs/plastic_8k_2l/leakage_2l.json": "f11827954965af909890b272596a26c7112162c665901cdcdcc9ca525238fbc5",
}
FROZEN_V1_TASKS_SHA = "013f9f75d411f01fb5218759ef5675bc351937d7bbd8359751aa841fc98c408c"

# read-only old 2L lambda_ep=1.0 fast references (context only; never modified)
OLD_REF_DIR = m2.ART2 / "fast"
OLD_REF_FILES_SHA256 = {
    "evals/eval_2l-p0.json": "f75c540910065c9e3d8ed97671e13900a644b8172b1fbdb2974d43c34352a746",
    "evals/eval_2l-p1.json": "9b8ce5ada2e1129fd0944765e11d0bb8ee381ff21087595757abe44041695012",
    "val/val_2l-p0.json": "e2c3222316811a43821263be1bce37e304d355128998f2162e4158b8fd5ed5bb",
    "val/val_2l-p1.json": "79d0b604901ba28d9afec206f33cf7c118a59b9bd8e237eb5ec5f5908d2344c8",
}
OLD_REF_EXPECTED = {
    # (role, family/subfield): expected values (guard against file swaps)
    ("2l-p0", "recall_far_acc"): 0.0, ("2l-p1", "recall_far_acc"): 0.0,
    ("2l-p0", "lm_block_bpb"): 2.63107, ("2l-p1", "lm_block_bpb"): 2.62736,
    ("2l-p0", "val_nll"): 6.725136, ("2l-p1", "val_nll"): 6.715586,
}

# probe: frozen-plan episodes OUTSIDE both the fast prefix (0..599) and the full prefix
# (0..68,357): indices 68,358..68,869 (512 eval-only episodes)
PROBE_EP_START = int(2 * BUDGETS[FULL]["steps"])
PROBE_EP_N = 512


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    return p8.sha_or_none(p) if p.exists() else None


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rel(path) -> str:
    p = Path(path)
    return str(p.relative_to(ROOT)).replace("\\", "/") if p.is_relative_to(ROOT) else str(p)


def budget_dir(budget: str) -> Path:
    if budget == FAST:
        return FAST_DIR
    if budget == FULL:
        return FULL_DIR
    raise ValueError(f"unknown budget {budget}")


def train_dir(budget: str, arm: str) -> Path:
    return budget_dir(budget) / arm


def evals_dir(budget: str) -> Path:
    return budget_dir(budget) / "evals"


def val_dir(budget: str) -> Path:
    return budget_dir(budget) / "val"


def results_paths(budget: str):
    return (ROOT / f"plastic_8k_2l_e8_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e8_results_{budget}.md")


def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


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
    b["lam_ep"] = LAM_EP
    b["pre_registered"] = True
    b["tokens_per_param"] = {arm: round(b["tokens_total"] / ARM_SPECS[arm]["params"], 3)
                             for arm in ARMS}
    b["evidence_label"] = EVIDENCE_LABEL[budget]
    return b


def engram_spec(tiny: bool = False, arm: str = None) -> dict:
    out = dict(e3.engram_spec(tiny=tiny))
    out["slow_consolidation"] = "capture-gated boundary transfer (E3c primary); E3 replay NOT used"
    out["slow_readout_amp"] = SLOW_READ_AMP
    out["capture"] = {
        "primary": "boundary", "tau_e": CS_TAU_E, "window": CS_WINDOW, "tau_slow": CS_TAU_SLOW,
        "ind_kappa": CS_IND_KAPPA, "ind_theta": CS_IND_THETA, "eta_e": CS_ETA_E,
        "eta_capture": CS_ETA_CAPTURE, "nov_threshold": CS_NOV_THRESHOLD,
        "slow_read_amp": SLOW_READ_AMP, "boundary_positions": [BOUNDARY_POS, 2 * BOUNDARY_POS,
                                                               3 * BOUNDARY_POS],
        "capture_signal": "S_t = 1 at the first token of a chunk after a chunk with writes",
        "capture_off": "S_t = 0 everywhere -> w2 bitwise zero",
        "tag_rule": "write event: f = k @ W1 (rank 16); e <- e*exp(-dt/4) + (f outer v); "
                    "g_ind = e*sigmoid(4*(|e|-0.25)); tau <- tau*exp(-dt/256) + g_ind",
        "capture_transfer": "w2 <- w2*exp(-dt/4096) + 1.0*S_t*tau_now; capture consumes the tag "
                            "(tau <- 0); bank keys/vals/occ/util untouched; all detached",
    }
    if arm is not None and arm in ARM_SPECS:
        out.update({"arm": arm, "variant": ARM_SPECS[arm]["variant"],
                    "capture_mode": ARM_SPECS[arm]["capture_mode"]})
    return out


def efficiency_spec() -> dict:
    """Analytic params / FLOPs / state accounting for the E8 engram language mapping."""
    d, dk, dv, R, N, H_g = D_MODEL, EN_DK, EN_DV, EN_SLOW_RANK, EN_SLOTS, EN_GATE_HIDDEN
    en_params = (2 * d + d * dk) + (2 * d + d * dv) + (dv * dk) + (dv * d) + \
                (3 * H_g + H_g + H_g + 1) + 1
    base_p0 = m2.flops_per_token(PLAIN_REF)
    base_p1 = m2.flops_per_token(DENSE_REF)
    dense_plastic_flops = int(base_p1["plastic_proj"] + base_p1["plastic_read"] +
                              base_p1["plastic_state"])
    # dense language mapping: every token is read; every chunk position t=1..T-1 writes
    # (per-token amortized over a 256-token chunk; episode = 4 chunks = 1,024 tokens)
    enc_key = 2 * d * dk                 # read key encode per token (write key = prior token key)
    enc_val = 2 * d * dv                 # value encode per write (255/256 of tokens)
    read_cleanup = (EN_CLEANUP_K * (2 * N * dk) + (EN_CLEANUP_K - 1) * (2 * dv * dk) +
                    EN_TOPK_READ * 2 * dv + (EN_TOPK_READ - 1))
    read_gate = 2 * (3 * H_g + H_g + H_g + 1)
    read_fast_out = 2 * dv * d
    read_slow = 2 * dk * R + 2 * R * dv + 2 * dv * d
    read = read_cleanup + read_gate + read_fast_out + read_slow
    write_bank = 2 * N * dk + 4 * (dk + dv)
    cascade = (2 * dk * R) + (2 * R * dv) + (5 * R * dv) + (2 * 3 * R * dv)
    capture_transfer = (3 * R * dv) * 3 / float(EP_LEN)   # 3 boundary captures per 1,024 tokens
    write = write_bank + cascade + capture_transfer
    extra = enc_key + (255.0 / 256.0) * enc_val + read + (255.0 / 256.0) * write
    per_token = {"encode_key": enc_key, "encode_value": (255.0 / 256.0) * enc_val,
                 "read_cleanup": read_cleanup, "read_gate": read_gate,
                 "read_fast_out": read_fast_out, "read_slow": read_slow,
                 "write_bank": (255.0 / 256.0) * write_bank,
                 "capture_cascade": (255.0 / 256.0) * cascade,
                 "capture_transfer": capture_transfer}
    return {
        "engram_added_params": int(en_params),
        "engram_total_params": int(m2.analytic_param_breakdown(PLAIN_REF)["total"] + en_params),
        "plain_total_params": int(m2.analytic_param_breakdown(PLAIN_REF)["total"]),
        "dense_parent_added_params": int(m2.analytic_param_breakdown(DENSE_REF)["plastic"]),
        "dense_parent_total_params": int(m2.analytic_param_breakdown(DENSE_REF)["total"]),
        "bank_added_params_vs_dense_ratio": round(en_params / 787984.0, 4),
        "dense_added_params_over_bank_ratio": round(787984.0 / en_params, 4),
        "base_plain_flops_per_token": int(base_p0["total"]),
        "dense_parent_total_flops_per_token": int(base_p1["total"]),
        "dense_parent_plastic_flops_per_token": dense_plastic_flops,
        "engram_added_flops_per_token": int(round(extra)),
        "engram_flops_breakdown_per_token": {k: round(v, 1) for k, v in per_token.items()},
        "engram_total_flops_per_token": int(round(base_p0["total"] + extra)),
        "engram_added_flops_ratio_vs_plain": round(extra / base_p0["total"], 4),
        "engram_added_flops_ratio_vs_dense_plastic": round(extra / max(dense_plastic_flops, 1), 4),
        "fast_bank_state_floats_capacity": int(N * (EN_KWTA + EN_DV + 2)),
        "fast_bank_state_floats_full_keys": int(N * (dk + dv + 2)),
        "slow_state_floats_per_episode": int(3 * R * dv + 3 + 1),
        "fixed_basis_floats": int(dk * R),
        "total_state_floats_episode": int(N * (dk + dv + 2) + 3 * R * dv + 3 + 1),
        "dense_parent_fast_state_floats": int(2 * 4 * 64 * 64),
        "write_positions_per_chunk": int(CTX - 1),
        "read_positions_per_chunk": int(CTX),
        "captures_per_episode": 3,
        "active_position_fraction_read": 1.0,
        "active_position_fraction_write": round((CTX - 1) / float(CTX), 5),
        "key_support_fraction": round(EN_KWTA / float(dk), 5),
        "note": ("analytic matmul counts (2 x MACs/FLOPs) per token under the dense language "
                 "mapping; Python sequential event-loop overhead is not in FLOPs (measured "
                 "wall-clock reported in smoke/results)."),
    }


# ============================================================ cascade helpers
def _cascade_matrices(M: int, device):
    """Lower-triangular decay matrices A[s,r] = a^(s-r) for r<=s (cached per M/device)."""
    key = (int(M), str(device))
    if key not in _DECAY_CACHE:
        idx = torch.arange(M, device=device)
        diff = (idx[:, None] - idx[None, :]).float()
        mask = idx[:, None] >= idx[None, :]
        z = torch.zeros((), device=device)
        A_e = torch.where(mask, torch.exp(-diff.clamp(min=0.0) / CS_TAU_E), z)
        A_t = torch.where(mask, torch.exp(-diff.clamp(min=0.0) / CS_WINDOW), z)
        pw_e = torch.exp(-idx.float() / CS_TAU_E)
        pw_t = torch.exp(-idx.float() / CS_WINDOW)
        _DECAY_CACHE[key] = (A_e, A_t, pw_e, pw_t)
    return _DECAY_CACHE[key]


def _cascade_vectorized(outer_all, e0, tau0):
    """Exact closed-form evaluation of the E3c/E4 tag cascade over M write events.

    e_s = a_e^s e0 + sum_{r<=s} a_e^(s-r) outer_r ; g_s = e_s sigmoid(k (|e_s|-theta)) ;
    tau_s = a_t^s tau0 + sum_{r<=s} a_t^(s-r) g_r. Detached inputs/outputs.
    """
    B, M, R, dv = outer_all.shape
    dev = outer_all.device
    A_e, A_t, pw_e, pw_t = _cascade_matrices(M, dev)
    e_flat = outer_all.permute(1, 0, 2, 3).reshape(M, B * R * dv)
    E = torch.matmul(A_e, e_flat) + pw_e.view(M, 1) * e0.reshape(1, B * R * dv)
    E4 = E.view(M, B, R, dv)
    G = E4 * torch.sigmoid(CS_IND_KAPPA * (E4.abs() - CS_IND_THETA))
    g_flat = G.reshape(M, B * R * dv)
    TAU = torch.matmul(A_t, g_flat) + pw_t.view(M, 1) * tau0.reshape(1, B * R * dv)
    return E4, TAU.view(M, B, R, dv)


def _cascade_sequential(outer_all, e0, tau0):
    """Reference sequential E4 cascade (same recurrence, for audit/tests)."""
    B, M, R, dv = outer_all.shape
    a_e = math.exp(-1.0 / CS_TAU_E)
    a_t = math.exp(-1.0 / CS_WINDOW)
    e, t = e0, tau0
    Es, Ts = [], []
    for ti in range(M):
        if ti > 0:
            e = e * a_e
            t = t * a_t
        e = e + outer_all[:, ti]
        g = e * torch.sigmoid(CS_IND_KAPPA * (e.abs() - CS_IND_THETA))
        t = t + g
        Es.append(e)
        Ts.append(t)
    return torch.stack(Es, 0), torch.stack(Ts, 0)


_DECAY_CACHE = {}


def _bank_write_seq_cpu(q_prev, v_w, keys, vals, occ, util, tau_alloc):
    """Exact sequential E3c sparse-bank write rule, evaluated on CPU float32 tensors.

    Semantics are IDENTICAL to the on-device sequential reference loop in
    `EngramLayerE8.forward` (same ops, same order, same clamps; audited against it): at each
    write event t = 0..M-1 (local positions 1..T-1) for every batch row independently:

      sims = keys @ q_t (occupied slots only); s* = max sim, m = argmax
      s* < tau_alloc  -> allocate first free slot (drop the write if the bank is full)
      s* >= tau_alloc -> overwrite slot m with the new key/novelty

    The dense 255-writes-per-chunk stream makes the event loop launch-bound on a GPU
    (~70 kernel launches per event), while the arithmetic is negligible; running the loop on
    CPU tensors is ~30x faster and bitwise-equivalent in keys/occ/util. Values are NOT
    returned: `last_w[b, n]` records the last write position landed in slot n (or -1), so the
    caller rebuilds `vals` on the training device with one `gather` from `v_w_all`, keeping
    the write-value autograd graph exactly as in the reference loop.

    Returns (keys, vals_detached, occ, util, last_w, counters, stat_sums, stat_weight).
    """
    B, M, dk = q_prev.shape
    N = keys.shape[1]
    dv = vals.shape[2]
    keys = keys.clone()
    vals = vals.clone()
    occ = occ.clone()
    util = util.clone()
    last_w = torch.full((B, N), -1, dtype=torch.long)
    cnt = {"wr": 0, "al": 0, "ov": 0, "dr": 0}
    ssum = {"write_max_sim_pre": 0.0, "write_novelty": 0.0, "write_alloc_frac": 0.0}
    sw = 0.0
    for ti in range(M):
        qk = q_prev[:, ti]
        sims = torch.bmm(keys, qk.unsqueeze(-1)).squeeze(-1)
        sims = sims.masked_fill(occ < 0.5, -1e9)
        max_sim, max_idx = sims.max(dim=-1)
        has_occ = occ.sum(-1) > 0.5
        max_sim_c = torch.where(has_occ, max_sim.clamp(min=-1.0), torch.zeros_like(max_sim))
        free = occ < 0.5
        has_free = free.any(-1)
        first_free = free.float().argmax(-1)
        alloc = max_sim_c < tau_alloc
        do_alloc = alloc & has_free
        do_over = ~alloc
        do_drop = alloc & (~has_free)
        target = torch.where(alloc, torch.where(has_free, first_free,
                                                torch.zeros_like(first_free)), max_idx)
        target = target.clamp(0, N - 1)
        m_eff = do_alloc | do_over
        idx_k = target[:, None, None].expand(-1, 1, dk)
        idx_v = target[:, None, None].expand(-1, 1, dv)
        tgt = target[:, None]
        old_k = keys.gather(1, idx_k)
        keys = keys.scatter(1, idx_k, torch.where(m_eff[:, None, None], qk.unsqueeze(1), old_k))
        old_v = vals.gather(1, idx_v)
        vals = vals.scatter(1, idx_v, torch.where(m_eff[:, None, None], v_w[:, ti].unsqueeze(1),
                                                  old_v))
        novelty = torch.clamp(1.0 - max_sim_c, 0.05, 1.0)
        old_occ = occ.gather(1, tgt)
        occ = occ.scatter(1, tgt, torch.where(m_eff[:, None], torch.ones_like(old_occ), old_occ))
        old_util = util.gather(1, tgt)
        util = util.scatter(1, tgt, torch.where(m_eff[:, None], novelty[:, None], old_util))
        old_lw = last_w.gather(1, tgt)
        pos = torch.full((B, 1), int(ti), dtype=torch.long)
        last_w = last_w.scatter(1, tgt, torch.where(m_eff[:, None], pos, old_lw))
        mw = m_eff.float()
        msum = float(mw.sum().clamp(min=1.0))
        cnt["wr"] += int(mw.sum())
        cnt["al"] += int(do_alloc.float().sum())
        cnt["ov"] += int(do_over.float().sum())
        cnt["dr"] += int(do_drop.float().sum())
        ssum["write_max_sim_pre"] += float((max_sim_c * mw).sum())
        ssum["write_novelty"] += float((novelty * mw).sum())
        ssum["write_alloc_frac"] += float(do_alloc.float().sum())
        sw += msum
    return keys, vals, occ, util, last_w, cnt, ssum, sw

# ============================================================ stats accumulator
class _Acc:
    """Weighted means (add: float or torch scalar -> one sync at result()) + add_mean."""

    def __init__(self):
        self.s, self.w, self.l = {}, {}, {}

    def add(self, name, val, weight=1.0):
        if torch.is_tensor(val) or torch.is_tensor(weight):
            v = val.detach() if torch.is_tensor(val) else float(val)
            w = weight.detach() if torch.is_tensor(weight) else float(weight)
            term = v * w
            self.s[name] = term if name not in self.s else self.s[name] + term
            self.w[name] = w if name not in self.w else self.w[name] + w
            return
        self.s[name] = self.s.get(name, 0.0) + float(val) * float(weight)
        self.w[name] = self.w.get(name, 0.0) + float(weight)

    def add_mean(self, name, val):
        self.l.setdefault(name, []).append(val)

    def result(self):
        out = {k: round(float(self.s[k]) / max(float(self.w[k]), 1e-9), 6) for k in self.s}
        for k, v in self.l.items():
            out[k] = round(float(np.mean([float(x) for x in v])), 6)
        return out


# ============================================================ capture-gated engram layer
class EngramLayerE8(e3c.EngramLayerE3c):
    """E3c capture-gated sparse engram bank ported to the 2L/8k language stream.

    Parameter/buffer set is EXACTLY E3/E3c (ln_k, w_k d_k=512, ln_v, w_v d_v=64, cleanup,
    w_out, gate_mlp, slow_scale, slow_w1 W1[d_k x 16] buffer, E3 symbol buffers unused at
    runtime). Bank geometry, novelty allocation, cleanup read, content gate, capture cascade
    and the isolated unit-amplitude slow readout are the E3c rules; only the write/read
    trigger is re-mapped to language tokens (see `mapping_spec`):

      * chunk-synchronous causal order: all reads (every token position of the chunk) use
        the bank state produced by EARLIER chunks (strictly before this chunk); the chunk's
        own writes (local positions t = 1..T-1; no write at local pos 0, no cross-chunk
        wrap) are then applied to the bank and carried to the next chunk. This is the exact
        E3/E3c write-phase -> read-phase separation applied chunk by chunk; within-chunk
        context is left to the attention blocks.
      * write event at local pos t: stored key = encode_key(ids_{t-1}) (detached), stored
        value = encode_value(ids_t) (write graph kept like E3/E3c -> ln_v/w_v get fast-read
        gradient; test/diagnostic flag 'write_detach' detaches it).
      * overflow branch (novel key, no free slot): write dropped (pre-registered).
      * capture boundary = first forward of the next chunk of the same episode (pos 256,
        512, 768 of a 1,024-token episode), E3c primary; E4 cascade constants unchanged.
    """

    VARIANTS = ("capture_slow", "capture_off")
    CAPTURE_MODES = {"capture_slow": "boundary", "capture_off": "off"}

    def __init__(self, d, tok_emb, variant="capture_slow", **kwargs):
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown E8 variant {variant}")
        super().__init__(d, tok_emb, variant=variant, **kwargs)

    def forward(self, x, ids, state=None, flags=None):
        B, T, d = x.shape
        dev = x.device
        xf = x.float()
        # fresh single-chunk forward (state=None): the bank is empty -> the readout is
        # identically zero; training NTP windows pass flags['fresh_no_read']=True (exact,
        # audited bitwise vs the full forward). No writes are needed because the returned
        # state is discarded (and audited bitwise-equal logits).
        fresh_no_read = bool(flags and flags.get("fresh_no_read"))
        if fresh_no_read and state is None:
            st_new = {"keys": torch.zeros(B, self.n_slots, self.dk, device=dev),
                      "vals": torch.zeros(B, self.n_slots, self.dv, device=dev),
                      "occ": torch.zeros(B, self.n_slots, device=dev),
                      "util": torch.zeros(B, self.n_slots, device=dev),
                      "w2": torch.zeros(B, self.slow_rank, self.dv, device=dev),
                      "e": torch.zeros(B, self.slow_rank, self.dv, device=dev),
                      "tau": torch.zeros(B, self.slow_rank, self.dv, device=dev),
                      "t_e": torch.zeros(B, device=dev), "t_t": torch.zeros(B, device=dev),
                      "t_w": torch.zeros(B, device=dev), "t_off": int(T),
                      "pending": torch.zeros(B, device=dev, dtype=torch.bool),
                      "n_captures": 0}
            stats = {"fresh_no_read": 1.0, "slow_w2_norm": 0.0, "bank_active": 0.0,
                     "bank_active_frac": 0.0, "n_writes": 0, "n_alloc": 0, "n_overwrite": 0,
                     "n_dropped": 0, "n_captures": 0}
            return xf, st_new, stats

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
        acc = _Acc()

        # ---- 1) boundary capture (E3c primary; identical math, all detached) ----
        # The capture EVENT bookkeeping (tag decay to the boundary, tau reset, clock update)
        # runs for both engram variants; the mechanism switch is S_t: capture_slow uses
        # S_t = 1, capture_off uses S_t = 0 (w2 receives nothing and stays bitwise zero,
        # n_captures stays 0). This is the pre-registered "same integration, capture S=0"
        # ablation: e/tau and the fast bank are bitwise equal between the two arms.
        if state is not None and self.capture_mode in ("boundary", "off") and bool(pending.any()):
            s_on = self.capture_mode == "boundary"
            t_b = float(t_off)
            pm = pending
            t_b_t = torch.full_like(t_t, t_b)
            dt_t = (t_b_t - t_t).clamp(min=0.0)
            tau_now = tau_tr * torch.exp(-dt_t / CS_WINDOW).view(B, 1, 1)
            dt_w = (t_b_t - t_w).clamp(min=0.0)
            w2 = w2 * torch.exp(-dt_w / CS_TAU_SLOW).view(B, 1, 1)
            if s_on:
                w2 = torch.where(pm.view(B, 1, 1), w2 + CS_ETA_CAPTURE * tau_now, w2)
                n_captures += int(pm.sum().item())
                acc.add_mean("cap_tag_norm", tau_now[pm].flatten(1).norm(dim=1).mean())
                acc.add_mean("cap_decay", torch.exp(-dt_t / CS_WINDOW)[pm].mean())
                acc.add_mean("cap_w2_norm", w2[pm].flatten(1).norm(dim=1).mean())
            tau_tr = torch.where(pm.view(B, 1, 1), torch.zeros_like(tau_tr), tau_tr)
            t_t = torch.where(pm, t_b_t, t_t)
            t_w = torch.where(pm, t_b_t, t_w)

        # ---- 2) encoders: read keys at every token; write values at local pos 1..T-1 ----
        q_all = self.encode_key(ids.reshape(-1)).view(B, T, self.dk)
        if T > 1:
            v_enc = self.encode_value(ids[:, 1:].reshape(-1)).view(B, T - 1, self.dv)
            v_all = torch.cat([torch.zeros(B, 1, self.dv, device=dev, dtype=torch.float32), v_enc],
                              dim=1)
        else:
            v_all = torch.zeros(B, T, self.dv, device=dev, dtype=torch.float32)

        # ---- 3) read at every position against the bank state BEFORE this chunk's writes ----
        skip_read = bool(flags and flags.get("skip_read"))
        out_flat = torch.zeros(B * T, d, device=dev, dtype=torch.float32)
        q_flat = q_all.reshape(B * T, self.dk)
        b_all = torch.arange(B, device=dev).repeat_interleave(T)
        RS = int(self.read_slice)
        rs = {"read_s_max": 0.0, "read_gate": 0.0, "read_r_norm": 0.0, "slow_r_norm": 0.0,
              "total_r_norm": 0.0, "slow_dir_r_cos": 0.0, "slow_read_abs": 0.0}
        rd_valid = 0.0
        rd_all = 0
        for s0 in ([] if skip_read else range(0, B * T, RS)):
            s1 = min(s0 + RS, B * T)
            q = q_flat[s0:s1]
            bsel = b_all[s0:s1]
            kk_b, vv_b, occ_b = keys[bsel], vals[bsel], occ[bsel]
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
            r_slow, r_slow_raw = self.slow_readout(q, gate, w2[bsel], r_ref=r, flags=flags)
            if not slow_on:
                r_slow = torch.zeros_like(r_slow)
            out_vals = F.linear(r_fast, self.w_out.weight) + F.linear(
                r_slow, self.w_out.weight.detach())
            if flags and flags.get("out_detach"):
                out_vals = out_vals.detach()
            out_flat[s0:s1] = out_vals
            nb = float(s1 - s0)
            rd_all += int(nb)
            vm = occ_has  # 1 where the bank is non-empty (valid read rows)
            rd_valid = rd_valid + vm.sum()
            rs["read_s_max"] = rs["read_s_max"] + (s_max.detach() * vm).sum()
            rs["read_gate"] = rs["read_gate"] + (gate.detach() * vm).sum()
            rs["read_r_norm"] = rs["read_r_norm"] + (r_fast.detach().norm(dim=-1) * vm).sum()
            rs["slow_r_norm"] = rs["slow_r_norm"] + (r_slow.detach().norm(dim=-1) * vm).sum()
            rs["total_r_norm"] = rs["total_r_norm"] + (
                (r_fast + r_slow).detach().norm(dim=-1) * vm).sum()
            rs["slow_dir_r_cos"] = rs["slow_dir_r_cos"] + (
                F.cosine_similarity(r_slow_raw, r, dim=-1).detach() * vm).sum()
            rs["slow_read_abs"] = rs["slow_read_abs"] + (
                r_slow_raw.detach().norm(dim=-1) * vm).sum()
        if torch.is_tensor(rd_valid) and float(rd_valid) > 0:
            for k_, v_ in rs.items():
                acc.add(k_, v_ / rd_valid, 1.0)
        elif not torch.is_tensor(rd_valid) and rd_valid > 0:
            for k_, v_ in rs.items():
                acc.add(k_, v_ / rd_valid, 1.0)
        acc.add("read_rows_frac_valid", (float(rd_valid) / max(rd_all, 1)) if rd_all else 0.0, 1.0)
        out = out_flat.view(B, T, d)
        x_out = xf + out

        # ---- 4) write events (local pos 1..T-1) + E4 capture cascade (C1..C5 rules) ----
        # Bank writes: the exact E3c sequential novelty-allocation rule (allocate first free
        # slot for a novel key, overwrite the most similar slot for a repeated key, drop on
        # overflow when full). Default fast path: the event loop runs on CPU float32 tensors
        # (`_bank_write_seq_cpu`, ~30x faster than the launch-bound on-device loop; bitwise
        # equal bank keys/occ/util) and the value tensor is rebuilt on the training device
        # from the last write position per slot so the write-value autograd graph is exactly
        # the reference's. flags['seq_ref']=True forces the plain on-device sequential
        # reference loop (audit/tests compare fast path vs reference state, loss, gradients).
        # E4 capture cascade: exact closed-form lower-triangular decay matmuls over all
        # write events (same recurrence as the sequential E3c cascade, audited against
        # _cascade_sequential); every cascade tensor is detached.
        n_writes = n_alloc = n_overwrite = n_dropped = 0
        n_wr_t, n_al_t, n_ov_t, n_dr_t = 0.0, 0.0, 0.0, 0.0
        write_detach = bool(flags and flags.get("write_detach"))
        skip_write = bool(flags and flags.get("skip_write"))
        seq_ref = bool(flags and flags.get("seq_ref"))
        if T > 1 and not skip_write:
            M = T - 1
            w1d = self.slow_w1.detach()
            v_w_all = v_all[:, 1:]
            q_prev = q_all[:, :-1].detach()
            feat_all = torch.matmul(q_prev, w1d)                       # (B, M, R)
            outer_all = (feat_all.unsqueeze(-1) * v_w_all.detach().unsqueeze(-2)).detach()
            t1 = torch.full((B,), float(t_off + 1), device=dev, dtype=torch.float32)
            e0 = e_tr * torch.exp(-(t1 - t_e).clamp(min=0.0) / CS_TAU_E).view(B, 1, 1)
            tau0 = tau_tr * torch.exp(-(t1 - t_t).clamp(min=0.0) / CS_WINDOW).view(B, 1, 1)
            cnt = {"wr": 0.0, "al": 0.0, "ov": 0.0, "dr": 0.0}

            def _general_step(ti2):
                nonlocal keys, vals, occ, util
                qk = q_prev[:, ti2]
                vv = v_w_all[:, ti2]
                vv_w = vv.detach() if write_detach else vv
                keys_d, occ_d, util_d = keys.detach(), occ.detach(), util.detach()
                sims = torch.bmm(keys_d, qk.unsqueeze(-1)).squeeze(-1)
                sims = sims.masked_fill(occ_d < 0.5, -1e9)
                max_sim, max_idx = sims.max(dim=-1)
                has_occ = occ_d.sum(-1) > 0.5
                max_sim_c = torch.where(has_occ, max_sim.clamp(min=-1.0),
                                        torch.zeros_like(max_sim))
                free = occ_d < 0.5
                has_free = free.any(-1)
                first_free = free.float().argmax(-1)
                alloc = max_sim_c < self.tau_alloc
                do_alloc = alloc & has_free
                do_over = ~alloc
                do_drop = alloc & (~has_free)
                target = torch.where(alloc, torch.where(has_free, first_free,
                                                        torch.zeros_like(first_free)), max_idx)
                target = target.clamp(0, self.n_slots - 1)
                m_eff = do_alloc | do_over
                idx_k = target[:, None, None].expand(-1, 1, self.dk)
                idx_v = target[:, None, None].expand(-1, 1, self.dv)
                old_k = keys.gather(1, idx_k)
                keys = keys.scatter(1, idx_k,
                                    torch.where(m_eff[:, None, None], qk.unsqueeze(1), old_k))
                old_v = vals.gather(1, idx_v)
                vals = vals.scatter(1, idx_v,
                                    torch.where(m_eff[:, None, None], vv_w.unsqueeze(1), old_v))
                novelty = torch.clamp(1.0 - max_sim_c, 0.05, 1.0)
                old_occ = occ.gather(1, target[:, None])
                occ = occ.scatter(1, target[:, None],
                                  torch.where(m_eff[:, None], torch.ones_like(old_occ), old_occ))
                old_util = util.gather(1, target[:, None])
                util = util.scatter(1, target[:, None],
                                    torch.where(m_eff[:, None], novelty[:, None], old_util))
                mw = m_eff.float()
                msum = mw.sum().clamp(min=1.0)
                cnt["wr"] = cnt["wr"] + mw.sum()
                cnt["al"] = cnt["al"] + do_alloc.float().sum()
                cnt["ov"] = cnt["ov"] + do_over.float().sum()
                cnt["dr"] = cnt["dr"] + do_drop.float().sum()
                acc.add("write_max_sim_pre", (max_sim_c * mw).sum() / msum, msum)
                acc.add("write_novelty", (novelty * mw).sum() / msum, msum)
                acc.add("write_alloc_frac", do_alloc.float().sum() / msum, msum)

            if seq_ref:
                for ti2 in range(M):
                    _general_step(ti2)
            else:
                # exact CPU-side sequential bank write (fast path; same rule, same order)
                kc, vc, oc, uc, lw, c_cpu, ssum, sw = _bank_write_seq_cpu(
                    q_prev.float().to("cpu"), v_w_all.detach().float().to("cpu"),
                    keys.detach().float().to("cpu"), vals.detach().float().to("cpu"),
                    occ.detach().float().to("cpu"), util.detach().float().to("cpu"),
                    self.tau_alloc)
                keys = kc.to(dev)
                occ = oc.to(dev)
                util = uc.to(dev)
                if write_detach:
                    vals = vc.to(dev)
                else:
                    lw_d = lw.to(dev)
                    win_v = v_w_all.gather(1, lw_d.clamp(min=0).unsqueeze(-1).expand(
                        -1, -1, self.dv))
                    vals = torch.where((lw_d >= 0).unsqueeze(-1), win_v, vals)
                for k_ in cnt:
                    cnt[k_] = float(c_cpu[k_])
                if sw > 0:
                    for k_ in ("write_max_sim_pre", "write_novelty", "write_alloc_frac"):
                        acc.add(k_, ssum[k_] / sw, sw)
            # ---- E4 capture cascade over all write events (detached) ----
            if seq_ref:
                E4, TAU4 = _cascade_sequential(outer_all, e0, tau0)
            else:
                E4, TAU4 = _cascade_vectorized(outer_all, e0, tau0)
            samp = list(range(0, M, 16))
            if samp:
                S = torch.tensor(samp, device=dev, dtype=torch.long)
                acc.add("write_outer_norm", outer_all[:, S].flatten(2).norm(dim=-1).mean(), 1.0)
                acc.add("e_norm", E4[S].flatten(2).norm(dim=-1).mean(), 1.0)
                acc.add("tau_norm", TAU4[S].flatten(2).norm(dim=-1).mean(), 1.0)
                g_s = E4[S] * torch.sigmoid(CS_IND_KAPPA * (E4[S].abs() - CS_IND_THETA))
                acc.add("tag_ind_norm", g_s.flatten(2).norm(dim=-1).mean(), 1.0)
            e_tr = E4[-1]
            tau_tr = TAU4[-1]
            t_e = torch.full((B,), float(t_off + M), device=dev, dtype=torch.float32)
            t_t = t_e
            pending = torch.ones_like(pending)
            n_writes = int(cnt["wr"])
            n_alloc = int(cnt["al"])
            n_overwrite = int(cnt["ov"])
            n_dropped = int(cnt["dr"])

        # ---- 5) diagnostics / new state ----
        acc.add_mean("slow_w2_norm", w2.norm(dim=(-1, -2)).mean())
        acc.add_mean("slow_scale", self.slow_scale.detach())
        acc.add_mean("bank_active", occ.detach().sum(-1).mean())
        acc.add_mean("bank_active_frac", occ.detach().sum(-1).mean() / self.n_slots)
        acc.add_mean("bank_occ_max", occ.detach().sum(-1).max())
        with torch.no_grad():
            kn = keys / (keys.norm(dim=-1, keepdim=True) + 1e-6)
            iu = torch.triu_indices(self.n_slots, self.n_slots, offset=1, device=dev)
            pc = (kn[:, iu[0]] * kn[:, iu[1]]).sum(-1)
            om = occ > 0.5
            pm = (om[:, iu[0]] & om[:, iu[1]]).float()
            cnt = pm.sum(-1).clamp(min=1.0)
            acc.add_mean("bank_key_pair_cos", ((pc * pm).sum(-1) / cnt).mean())
        stats = acc.result()
        stats.update({"n_writes": n_writes, "n_alloc": n_alloc, "n_overwrite": n_overwrite,
                      "n_dropped": n_dropped, "n_captures": n_captures})
        new_state = {"keys": keys, "vals": vals, "occ": occ, "util": util, "w2": w2,
                     "e": e_tr, "tau": tau_tr, "t_e": t_e, "t_t": t_t, "t_w": t_w,
                     "t_off": t_off + T, "pending": pending, "n_captures": n_captures}
        return x_out, new_state, stats


class EngramTwoLLME8(m2.TwoLLM):
    """2L/8k plain CortexLM skeleton + EngramLayerE8 side-path before ln_f (E3/E3c placement)."""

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
        self.kind = "engram"        # stateful streaming model (E8Scorer)
        self.stateful = True
        self.engram = None
        if en:
            self.engram = EngramLayerE8(
                d=int(full["d_model"]), tok_emb=self.tok_emb,
                variant=str(en["variant"]),
                dk=int(en["dk"]), kwta=int(en["kwta"]), dv=int(en["dv"]),
                n_slots=int(en["n_slots"]), topk_read=int(en["topk_read"]),
                temp=float(en["temp"]), cleanup_k=int(en["cleanup_k"]),
                gate_hidden=int(en["gate_hidden"]), slow_rank=int(en["slow_rank"]),
                replay_steps=int(en["replay_steps"]), replay_lr=float(en["replay_lr"]),
                slow_w1_std=float(en["slow_w1_std"]), tau_alloc=float(en["tau_alloc"]),
                tau_overwrite=float(en["tau_overwrite"]), replay_mode="engram",
                slow_scale_init=float(en["slow_scale_init"]),
                o_init_std=0.02 / math.sqrt(2 * int(full["n_layers"])))
            self.engram.read_slice = int(en.get("read_slice", 256))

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


# ================================================================== model build
def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown E8 arm {arm}")
    spec = ARM_SPECS[arm]
    if spec["kind"] == "engram":
        cfg = m2.cfg_for_arm(PLAIN_REF, tiny=tiny, seed=seed)
        cfg["name"] = "plastic_8k_2l_e8"
        cfg["arm"] = arm
        cfg["card_e8"] = CARD
        ens = engram_spec(tiny=tiny)
        ens.update({"variant": spec["variant"], "capture_mode": spec["capture_mode"],
                    "replay_mode": "engram", "read_slice": 256})
        if tiny:
            ens["read_slice"] = 64
        cfg["engram"] = ens
        return cfg
    base = PLAIN_REF if spec["kind"] == "none" else DENSE_REF
    cfg = m2.cfg_for_arm(base, tiny=tiny, seed=seed)
    cfg["name"] = "plastic_8k_2l_e8"
    cfg["arm"] = arm
    cfg["card_e8"] = CARD
    return cfg


def build_model_from_cfg(cfg: dict, device=None):
    if cfg.get("engram"):
        model = EngramTwoLLME8(cfg)
        model.engram.read_slice = int(cfg["engram"].get("read_slice", 256))
    else:
        model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = build_model_from_cfg(cfg, device=device)
    return model, cfg


def analytic_param_breakdown(arm: str) -> dict:
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown E8 arm {arm}")
    spec = ARM_SPECS[arm]
    if spec["kind"] == "engram":
        b = dict(e3.analytic_param_breakdown("e3-engram-replay"))
        b["layout"] = "engram_language"
        b["arm"] = arm
        b["variant"] = spec["variant"]
        b["capture_mode"] = spec["capture_mode"]
        return b
    base = PLAIN_REF if spec["kind"] == "none" else DENSE_REF
    b = dict(m2.analytic_param_breakdown(base))
    b["arm"] = arm
    b["variant"] = None
    b["capture_mode"] = None
    return b


def flops_per_token(arm: str, T: int | None = None) -> dict:
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown E8 arm {arm}")
    spec = ARM_SPECS[arm]
    if spec["kind"] == "engram":
        base = m2.flops_per_token(PLAIN_REF) if T is None else m2.flops_per_token(PLAIN_REF, T)
        eff = efficiency_spec()
        out = dict(base)
        out["engram"] = int(eff["engram_added_flops_per_token"])
        out["total"] = int(round(base["total"] + eff["engram_added_flops_per_token"]))
        out["arm"] = arm
        return out
    base = PLAIN_REF if spec["kind"] == "none" else DENSE_REF
    out = dict(m2.flops_per_token(base) if T is None else m2.flops_per_token(base, T))
    out["engram"] = 0
    out["arm"] = arm
    return out


def param_norms(model) -> dict:
    return m2.param_norms(model)


# ====================================================================== objective / trainer
def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


def e8_step_loss(model, mm, win_row, eps, step, device, lam_ep=None, flags=None,
                 ep_streams=None, auto_skip=True):
    """One optimisation step -> (loss, info). loss = CE_ntp + lambda_ep * CE_episodes.

    Parent token mix (identical to plastic_8k.train_step_loss / plastic_8k_obj obj-ep-*):
    8 frozen NTP windows (2,048 NTP targets) + 2 frozen literal-only 1,024-token episodes
    (4 x 256 chunks with streaming state carried). `lam_ep` overrides the pre-registered
    LAM_EP (used by the objective equivalence/gradient tests).

    Exact training fast-path flags for the engram arms (no explicit `flags` passed):
      * NTP windows: fresh single-chunk forward -> empty bank -> engram output identically
        zero; flags['fresh_no_read']=True skips the engram compute (bitwise-equal logits);
      * episode chunks 0..2: every supervised loss position of the frozen plan lies in the
        final chunk (p8.train_step_loss asserts this), so chunks 0..2 reads never enter the
        loss and never enter the state; flags['skip_read']=True (out=0) is exact;
      * episode chunk 3 (final): its writes are never read again (episode ends, state is
        discarded); flags['skip_write']=True is exact.
    All three are audited against the full-forward loss AND all parameter gradients.
    """
    lam = float(LAM_EP if lam_ep is None else lam_ep)
    is_engram = getattr(model, "kind", "none") == "engram"
    auto_skip = bool(auto_skip) and is_engram and flags is None
    # 1) 8 NTP windows (independent fresh 256-token windows)
    xs, ys = [], []
    for j in range(NTP_SLOTS):
        off = int(win_row[j][0])
        xs.append(np.asarray(mm[off:off + CTX], dtype=np.int64))
        ys.append(np.asarray(mm[off + 1:off + CTX + 1], dtype=np.int64))
    x = torch.from_numpy(np.stack(xs)).to(device)
    y = torch.from_numpy(np.stack(ys)).to(device)
    ntp_flags = dict(flags) if flags else {}
    if is_engram and not ntp_flags.get("force_engram"):
        # empty bank on a fresh single-chunk forward -> engram readout identically zero;
        # skip the engram compute (bitwise-equal logits, audited)
        ntp_flags["fresh_no_read"] = True
    logits, _h, _st, lstats = model.forward_chunk(x, state=None,
                                                  flags=ntp_flags if ntp_flags else None)
    ce_ntp = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
    info = {"ce_ntp": round(float(ce_ntp.detach()), 6), "lam_ep": lam}
    st_acc = {}
    for lk, st in lstats.items():
        _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
    # 2) 2 episodes x 4 chunks (state carried with grad through the 1,024-token stream)
    ep_losses, ep_types, streams = [], [], []
    if ep_streams is not None:
        if len(ep_streams) != EP_SLOTS:
            raise ValueError(f"ep_streams must have {EP_SLOTS} entries")
        for st in ep_streams:
            streams.append((np.asarray(st[0], dtype=np.int64), list(st[1]), list(st[2]),
                            int(st[3])))
    else:
        for slot in range(EP_SLOTS):
            idx = step * EP_SLOTS + slot
            sx, lpos, sgold = p8.make_episode_stream(mm, eps, idx)
            streams.append((sx, lpos, sgold, int(eps["kind"][idx])))
    xb = torch.from_numpy(np.stack([s[0] for s in streams])).to(device)
    state = None
    ep_logits_last = None
    for c in range(EP_CHUNKS):
        xc = xb[:, c * CTX:(c + 1) * CTX]
        if auto_skip:
            fc = {"skip_read": True} if c < EP_CHUNKS - 1 else {"skip_write": True}
        else:
            fc = flags
        logits_c, _h, state, lstats_c = model.forward_chunk(xc, state=state, flags=fc)
        if c == EP_CHUNKS - 1:
            ep_logits_last = logits_c.float()
        for lk, st in lstats_c.items():
            _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
    tot = 0.0
    n_sc = 0
    per_kind = {}
    for b, (sx, lpos, sgold, kind_b) in enumerate(streams):
        for i, p in enumerate(lpos):
            local = p - (EP_CHUNKS - 1) * CTX
            if not (0 <= local < CTX):
                raise RuntimeError(f"episode loss position {p} outside final chunk")
            lp = ep_logits_last[b, local]
            ce = F.cross_entropy(lp.unsqueeze(0), torch.tensor([sgold[i]], device=device))
            tot = tot + ce
            pk = per_kind.setdefault(int(kind_b), [0.0, 0])
            pk[0] += float(ce.detach())
            pk[1] += 1
            n_sc += 1
        ep_types.append(kind_b)
    ce_ep = tot / max(n_sc, 1)
    info["ce_ep"] = round(float(ce_ep.detach()), 6)
    info["ep_n_scored"] = int(n_sc)
    info["ep_types"] = ep_types
    info["ce_long"] = round(per_kind[0][0] / per_kind[0][1], 6) if per_kind.get(0, [0, 0])[1] else None
    info["ce_short"] = round(per_kind[1][0] / per_kind[1][1], 6) if per_kind.get(1, [0, 0])[1] else None
    info["per_kind"] = {str(k): {"ce": round(v[0] / max(v[1], 1), 6), "n_scored": int(v[1])}
                        for k, v in sorted(per_kind.items())}
    loss = ce_ntp + lam * ce_ep
    info["loss"] = round(float(loss.detach()), 6)
    info["ce_ep_contrib"] = round(float(lam * ce_ep.detach()), 6)
    info["stats"] = _mean_stats(st_acc)
    return loss, info


def train_cmd(args):
    arm = args.arm
    if arm not in ARMS:
        raise ValueError(f"unknown E8 arm {arm}")
    budget = args.budget or DEFAULT_BUDGET
    if budget == FULL and not args.tiny:
        check_full_snapshot()
    bspec = budget_spec(budget)
    out_dir = Path(args.out_dir) if args.out_dir else train_dir(budget, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(SEED)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    model, cfg = build_model(arm, tiny=bool(args.tiny), seed=SEED, device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                            weight_decay=p8.WD)
    target_steps = int(args.max_steps) if args.max_steps else int(bspec["steps"])
    warmup = int(min(bspec["warmup"], max(1, target_steps // 10))) if budget == FAST \
        else int(bspec["warmup"])
    if args.max_steps and budget == FULL:
        warmup = int(min(bspec["warmup"], max(1, target_steps // 10)))
    log_every = int(args.log_every if args.log_every is not None else bspec["log_every"])
    val_every = int(args.val_every if args.val_every is not None else bspec["val_every"])
    ckpt_every = int(bspec["ckpt_every"])
    state = {"arm": arm, "budget": budget, "step": 0, "target_steps": target_steps,
             "warmup": warmup, "completed": False, "history": [], "train_seconds": 0.0,
             "tokens_seen": 0, "seed": SEED, "tokens_per_step": TOKENS_PER_STEP,
             "lam_ep": LAM_EP, "n_params": model.num_params(),
             "n_added_params": model.n_added_params(), "card_e8": CARD, "from_scratch": True,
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
        print(f"[p8-2l-e8-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "arm_spec": ARM_SPECS[arm], "budget": budget, "budget_spec": bspec,
        "objective": OBJECTIVE_SPEC, "mapping_spec": mapping_spec(),
        "engram_spec": (engram_spec(arm=arm) if ARM_SPECS[arm]["kind"] == "engram" else None),
        "config": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(), "seed": SEED, "steps": target_steps,
        "warmup": warmup, "tokens_per_step": TOKENS_PER_STEP,
        "tokens_total": target_steps * TOKENS_PER_STEP, "lam_ep": LAM_EP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD, "from_scratch": True,
        "device": str(device), "started": now_utc()}, indent=1), encoding="utf-8")
    print(f"[p8-2l-e8-train] arm={arm} budget={budget} kind={ARM_SPECS[arm]['kind']} "
          f"params={model.num_params()} added={model.n_added_params()} steps={target_steps} "
          f"warmup={warmup} lam_ep={LAM_EP} tokens/step={TOKENS_PER_STEP} device={device} "
          f"max_seconds={args.max_seconds} tiny={bool(args.tiny)}", flush=True)
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    val_starts = p8.val_starts_grid(len(val_mm))
    steps_data = win["steps_data"]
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
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            loss, info = e8_step_loss(model, mm, steps_data[s % len(steps_data)], eps, s, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["loss"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if (state["step"] % log_every == 0 or state["step"] == 1 or
                state["step"] == state["target_steps"]):
            rec = {"step": state["step"], "lr": round(lr, 8),
                   "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1),
                   **info, "weight_norms": param_norms(model)}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-e8-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"loss={info['loss']:.4f} ntp={info['ce_ntp']:.4f} ep={info['ce_ep']:.4f} "
                  f"lr={lr:.2e} ({rec['elapsed_s']}s)", flush=True)
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            ev = p8.eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev,
                   "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-e8-val] {arm} step={state['step']} val_nll={ev['val_nll']:.4f} "
                  f"top1={ev['val_top1']:.4f}", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-e8-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt,
                 state if not state["completed"] else {**state, "opt_saved": False})
    peak_vram = None
    if device.type == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated())
    out = {
        "created_utc": now_utc(), "card_e8": CARD, "arm": arm, "arm_spec": ARM_SPECS[arm],
        "budget": budget, "budget_spec": bspec, "objective": OBJECTIVE_SPEC,
        "mapping_spec": mapping_spec(),
        "engram_spec": (engram_spec(arm=arm) if ARM_SPECS[arm]["kind"] == "engram" else None),
        "config": cfg, "completed": bool(state["completed"]),
        "step": int(state["step"]), "target_steps": int(state["target_steps"]),
        "warmup": int(warmup), "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "peak_vram_mib": None if peak_vram is None else round(peak_vram / 1048576.0, 1),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm),
        "flops_per_token": flops_per_token(arm), "efficiency_spec": efficiency_spec(),
        "seed": SEED, "lr": p8.LR, "lr_min": p8.LR_MIN, "lam_ep": LAM_EP, "from_scratch": True,
        "history": state["history"], "ckpt_sha256": sha_or_none(ckpt_path),
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN),
        "windows_sha256": sha_or_none(p8.WINDOWS_PATH),
        "episodes_sha256": sha_or_none(p8.EPISODES_PATH),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e8-train] {arm} step={state['step']}/{state['target_steps']} "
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
        print(f"[p8-2l-e8-val] exists, skipping {out_path}", flush=True)
        return _read_json(out_path)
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
    out = {"schema": "plastic_8k_2l_e8_val_v1", "created_utc": now_utc(), "card_e8": CARD,
           "arm": arm, "budget": budget, "lam_ep": LAM_EP,
           "step": int(ck["state"].get("step", -1)),
           "checkpoint_sha256": sha_or_none(ckpt_path),
           "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
           "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
           "val_eval_batches": p8.VAL_EVAL_BATCHES, "val_batch": p8.VAL_BATCH, "val_ctx": CTX,
           "val_bin_sha256": sha_or_none(p8.VAL_BIN), "elapsed_s": round(time.time() - t0, 1),
           "evidence_label": EVIDENCE_LABEL[budget]}
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e8-val] {arm} [{budget}] val_nll={out['val_nll']:.5f} "
          f"bpb={out['val_bpb']:.4f} ({out['elapsed_s']}s)", flush=True)
    return out


# ====================================================================== scoring
class E8Scorer(p8.StreamScorer):
    """Streaming scorer for E8 (engram arms carry the engram state across chunks; E8 plugs)."""

    PLUG_FLAGS = {"slow_off": {"slow": "off"}, "fast_off": {"fast": "off"},
                  "gateoff": {"gate": "off"}, "gate1": {"gate": "one"}}

    def __init__(self, model, device, plug=None, use_amp=True):
        self.model = model
        self.device = device
        self.plug = plug
        self.use_amp = bool(use_amp) and device.type == "cuda"
        self.has_state = getattr(model, "kind", "none") != "none"
        self.stateoff = (plug == "stateoff")
        if plug in (None, "stateoff"):
            self.base_flags = None
        elif plug in self.PLUG_FLAGS:
            self.base_flags = dict(self.PLUG_FLAGS[plug])
        elif plug == "randomwrite":
            self.base_flags = {"randomwrite": True}
        else:
            raise ValueError(f"unknown E8 plug {plug}")
        self._prompt_cache = {}

    def _flags(self, chunk_idx):
        if self.plug == "randomwrite":
            return {"randomwrite": True, "rw_seed": p8.RW_BASE_SEED + int(chunk_idx)}
        return self.base_flags


def eval_cmd(args):
    arm = args.arm
    if arm not in ARMS:
        raise ValueError(f"unknown E8 arm {arm}")
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    if plug is not None and plug not in PLUGS.get(arm, ()):
        raise ValueError(f"plug {plug} not registered for arm {arm} (plugs {PLUGS.get(arm)})")
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-e8-eval] exists, skipping {out_path}", flush=True)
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
    tasks, meta, by_fam, tsha = p8.load_dev_tasks()
    scorer = E8Scorer(model, device, plug=plug, use_amp=not bool(args.no_amp))
    t0 = time.time()
    fams = {}
    for fam in p8.FAMILIES:
        fams[fam] = p8.eval_family(scorer, by_fam[fam], fam)
        print(f"[p8-2l-e8-eval] {arm}{'@' + plug if plug else ''} [{budget}] {fam}: "
              f"{fams[fam]['summary']} ({fams[fam]['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e8_eval_v1", "created_utc": now_utc(), "card_e8": CARD,
        "arm": arm, "budget": budget, "plug": plug, "lam_ep": LAM_EP, "config": cfg,
        "kind": ARM_SPECS[arm]["kind"],
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "checkpoint": _rel(ckpt_path),
        "checkpoint_sha256": sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "tasks_sha256": tsha, "dev_meta_schema": meta["schema"],
        "families": fams, "elapsed_s": round(time.time() - t0, 1),
        "device": str(device), "amp": not bool(args.no_amp) and device.type == "cuda",
        "plug_description": PLUG_DESCRIPTION.get(plug, "learned"),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e8-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


# ====================================================================== summarize
def _fams_rows(ev, fam):
    return ev["families"][fam]["rows"]


def _task_ci(rows_a, rows_b):
    return p8.cont_pair_test(rows_a, rows_b, field="nll_per_token", n_boot=int(N_BOOT))


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _fmt_ci(ci):
    if ci is None:
        return "n/a"
    return f"[{ci[0]:+.4g}, {ci[1]:+.4g}]"


def mcnemar_min_discordant(alpha: float = 0.05, m_holm: int = 1):
    k = 1
    while sc.mcnemar_exact(k, 0) > alpha / max(int(m_holm), 1) and k < 100000:
        k += 1
    return int(k)


def _old_refs_context(budget: str) -> dict:
    """Read-only old 2L/8k lambda_ep=1.0 references (context only; hash + value verified)."""
    out = {"note": ("read-only old 2L/8k lambda_ep=1.0 runs (plastic_8k_2l_results_fast.json); "
                    "context only, never retrained or modified; same 300-step fast budget only"),
           "sha_checks": {}, "arms": {}}
    for relp, sha_exp in OLD_REF_FILES_SHA256.items():
        p = OLD_REF_DIR / relp
        got = sha_or_none(p)
        out["sha_checks"][relp] = {"expected": sha_exp, "got": got, "ok": got == sha_exp}
    res_p = ROOT / "plastic_8k_2l_results_fast.json"
    out["results_fast_sha256"] = sha_or_none(res_p)
    if res_p.exists():
        r = _read_json(res_p)
        for arm in OLD_REFS:
            a = r["arms"].get(arm)
            if not a:
                continue
            out["arms"][arm] = {
                "params": a.get("params"), "added_params": a.get("added_params"),
                "recall_far_acc": a["summaries"]["recall_far"]["acc"],
                "lm_block_bpb": a["summaries"]["lm_block"]["bpb"],
                "cloze_open_acc": a["summaries"]["cloze_open"]["acc"],
                "cloze_mc_acc": a["summaries"]["cloze_mc"]["acc"],
                "recall_near_acc": a["summaries"]["recall_near"]["acc"],
                "val_nll": (a.get("val") or {}).get("val_nll"),
                "train": a.get("train"),
            }
    out["values_match_expected"] = all(
        (out["arms"].get(arm, {}).get(k) is not None and
         abs(float(out["arms"][arm][k]) - float(v)) < 1e-6)
        for (arm, k), v in OLD_REF_EXPECTED.items())
    out["context_only_at_full"] = bool(budget == FULL)
    return out


def _hole_ok(vals):
    return all(v is not None for v in vals)


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    if budget not in BUDGETS:
        raise ValueError(f"unknown budget {budget}")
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
    res = {
        "schema": "plastic_8k_2l_e8_results_v1", "created_utc": now_utc(), "card_e8": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e3c_card": PARENT_E3C_CARD,
        "budget": budget, "budget_spec": bspec, "objective": OBJECTIVE_SPEC,
        "mapping_spec": mapping_spec(), "engram_spec": (engram_spec(arm=PRIMARY)),
        "efficiency_spec": efficiency_spec(), "seed": SEED, "single_seed": True,
        "pre_registered": bool(budget == FULL), "evidence_label": EVIDENCE_LABEL[budget],
        "protocol": PROTOCOL, "dev_tasks_sha256": meta["tasks_sha256"],
        "dev_meta_schema": meta["schema"], "arms_in_summary": list(ARMS), "arms": {},
    }
    for arm in ARMS:
        ev = evs[arm]
        vp = vd / f"val_{arm}.json"
        tp = train_dir(budget, arm) / "train.json"
        tr = _read_json(tp) if tp.exists() else None
        sp = SMOKE_DIR / f"smoke_{arm}.json"
        sm = _read_json(sp) if sp.exists() else None
        hist = [h for h in (tr or {}).get("history", []) if "stats" in h]
        engram_tail = None
        if hist:
            tail_n = max(1, len(hist) // 4)
            keys = sorted(hist[-1]["stats"].keys())
            engram_tail = {k: round(float(np.mean([h["stats"].get(k, 0.0) for h in hist[-tail_n:]])), 6)
                           for k in keys}
        res["arms"][arm] = {
            "role": ARM_SPECS[arm]["role"], "kind": ARM_SPECS[arm]["kind"],
            "variant": ARM_SPECS[arm]["variant"], "capture_mode": ARM_SPECS[arm]["capture_mode"],
            "params": ev.get("params"), "added_params": ev.get("added_params"),
            "param_breakdown": analytic_param_breakdown(arm),
            "flops_per_token": flops_per_token(arm),
            "checkpoint_sha256": ev.get("checkpoint_sha256"),
            "train_step": ev.get("train_step"),
            "train": ({"completed": tr.get("completed"), "step": tr.get("step"),
                       "target_steps": tr.get("target_steps"),
                       "tokens_seen": tr.get("tokens_seen"),
                       "train_seconds": tr.get("train_seconds"),
                       "tok_per_s": tr.get("tok_per_s"),
                       "peak_vram_mib": tr.get("peak_vram_mib"),
                       "lam_ep": tr.get("lam_ep")} if tr else None),
            "val": (_read_json(vp) if vp.exists() else None),
            "smoke": ({"steady_step_s": sm.get("steady_step_s"),
                       "peak_vram_mb": sm.get("peak_vram_mb"),
                       "tokens_per_s": sm.get("tokens_per_s")} if sm else None),
            "summaries": {fam: ev["families"][fam]["summary"] for fam in p8.FAMILIES},
            "train_diagnostics_tail": engram_tail,
            "eval_elapsed_s": ev.get("elapsed_s"),
            "objective_matches": bool(
                abs(float(ev.get("lam_ep", -1)) - LAM_EP) < 1e-12 and
                (tr is None or abs(float(tr.get("lam_ep", -1)) - LAM_EP) < 1e-12)),
        }

    # ---- recall_far family (Holm m = 4) ----
    rfam = {}
    ps = []
    for a, b, label in RECALL_COMPARISONS:
        pt = sc.paired_primary_test(_fams_rows(evs[a], p8.PRIMARY_FAMILY),
                                    _fams_rows(evs[b], p8.PRIMARY_FAMILY), field="correct",
                                    cluster_key="book", n_boot=int(N_BOOT), seed=1234)
        ct = _task_ci(_fams_rows(evs[a], p8.PRIMARY_FAMILY), _fams_rows(evs[b], p8.PRIMARY_FAMILY))
        rec = {"label": label, "a": a, "b": b, "top1": pt, "nll": ct}
        rfam[f"{a}_vs_{b}"] = rec
        ps.append(pt["mcnemar_exact_p"])
    adjs = sc.holm(ps)
    for (a, b, _label), p_adj in zip(RECALL_COMPARISONS, adjs):
        rec = rfam[f"{a}_vs_{b}"]
        pt = rec["top1"]
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        ci_task = pt["task_bootstrap_ci_pp"]
        improving = pt["diff_pp"] > 0
        ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
        ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
        acc_a = evs[a]["families"][p8.PRIMARY_FAMILY]["summary"]["acc"]
        rec["holm_adjusted_p"] = round(float(p_adj), 6)
        rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
        rec["ci_task_excludes_zero"] = bool(ci_task_excl)
        rec["candidate_recall_far_acc"] = acc_a
        rec["informative_floor"] = RECALL_FAR_FLOOR
        rec["cleared_gain"] = bool(improving and ci_cl_excl and ci_task_excl and
                                   float(p_adj) < 0.05 and acc_a >= RECALL_FAR_FLOOR)
        rec["direction"] = "gain" if improving else ("loss" if pt["diff_pp"] < 0 else "tie")
    res["recall_family"] = {
        "arm": PRIMARY, "endpoint": ("recall_far span-exact top-1 (paired exact two-sided "
                                     "McNemar + 29-book cluster bootstrap + task bootstrap 95% CI, "
                                     "Holm m=4, informative floor >= 5%)"),
        "holm_m": HOLM_M_RECALL, "recall_far_floor": RECALL_FAR_FLOOR,
        "comparisons": rfam,
    }

    # ---- lm_block BPB family (Holm m = 3; language health / non-inferiority) ----
    lfam = {}
    for a, b, label in LM_COMPARISONS:
        r = p8.cont_pair_test(_fams_rows(evs[a], "lm_block"), _fams_rows(evs[b], "lm_block"),
                              field="bpb", n_boot=int(N_BOOT))
        ci = r["cluster_bootstrap_ci"]
        rec = {"label": label, "a": a, "b": b, "mean_diff_bpb": r["mean_diff"],
               "ci_block_bootstrap": ci, "task_bootstrap_ci": r["task_bootstrap_ci"],
               "n_blocks": r["n"], "ni_margin_bpb": LANG_NI_MARGIN_BPB,
               "diff": round(float(evs[a]["families"]["lm_block"]["summary"]["bpb"] -
                                   evs[b]["families"]["lm_block"]["summary"]["bpb"]), 6),
               "bpb_a": evs[a]["families"]["lm_block"]["summary"]["bpb"],
               "bpb_b": evs[b]["families"]["lm_block"]["summary"]["bpb"],
               "cleared_non_inferior": bool(r["mean_diff"] <= LANG_NI_MARGIN_BPB and
                                            ci[1] <= LANG_NI_MARGIN_BPB),
               "harm": bool(r["mean_diff"] > LANG_NI_MARGIN_BPB and ci[0] > 0.0)}
        lfam[f"{a}_vs_{b}"] = rec
    res["lm_family"] = {
        "endpoint": ("lm_block BPB (paired 29-book block bootstrap 95% CI on per-block BPB = "
                     "nll/n_tokens/ln2/bytes_per_token; non-inferiority margin "
                     f"+{LANG_NI_MARGIN_BPB} BPB)"),
        "holm_m": HOLM_M_LM, "ni_margin_bpb": LANG_NI_MARGIN_BPB, "comparisons": lfam,
    }

    # ---- no-harm families vs plain e8-p0-obj001 (cloze_open, cloze_mc, recall_near; Holm m=3) ----
    others = {}
    for fam in ("cloze_open", "cloze_mc", "recall_near"):
        recs = {}
        ps_h = []
        for arm in (PRIMARY, CAPTURE_OFF):
            pt = sc.paired_primary_test(_fams_rows(evs[arm], fam),
                                        _fams_rows(evs[PLAIN], fam), field="correct",
                                        cluster_key="book", n_boot=int(N_BOOT), seed=1234)
            recs[arm] = {"label": f"{arm} vs {PLAIN}", "top1": pt}
            ps_h.append(pt["mcnemar_exact_p"])
        adjs_h = sc.holm(ps_h)
        for arm, pa in zip((PRIMARY, CAPTURE_OFF), adjs_h):
            r = recs[arm]["top1"]
            ci = r["cluster_bootstrap_pooled_ci_pp"]
            recs[arm]["holm_adjusted_p"] = round(float(pa), 6)
            recs[arm]["harm"] = bool(ci[1] < 0 and float(pa) < 0.05)
            recs[arm]["gain"] = bool(ci[0] > 0 and float(pa) < 0.05)
        others[fam] = recs
    res["other_families_vs_plain"] = {"comparator": PLAIN, "holm_m": HOLM_M_HARM,
                                      "families": others}

    # ---- MDE ----
    k_min = mcnemar_min_discordant(0.05, HOLM_M_RECALL)
    n_far = int(evs[PLAIN]["families"][p8.PRIMARY_FAMILY]["summary"]["n"])
    p0_far = evs[PLAIN]["families"][p8.PRIMARY_FAMILY]["summary"]["acc"]
    res["mde"] = {
        "recall_far_n": n_far, "p0_recall_far_acc": p0_far,
        "normal_approx_mde_pp_at_p0": sc.mde_pp(p0_far, n_far),
        "normal_approx_degenerate_at_zero": bool(p0_far == 0.0),
        "min_discordant_net_gains_holm4_zero_losses": k_min,
        "min_discordant_pp": round(100.0 * k_min / max(n_far, 1), 2),
        "informative_floor_frac": RECALL_FAR_FLOOR,
        "informative_floor_k": int(math.ceil(RECALL_FAR_FLOOR * n_far)),
        "lm_block_n_blocks": int(evs[PLAIN]["families"]["lm_block"]["summary"]["n_blocks"]),
        "note": ("at p0 = 0 the normal-approx MDE degenerates; the exact McNemar bar after "
                 f"Holm m={HOLM_M_RECALL} needs >= {k_min} net discordant gains with zero losses "
                 f"(= {100.0 * k_min / max(n_far, 1):.1f} pp on n={n_far}); the pre-registered "
                 f"informative floor is >= {int(100 * RECALL_FAR_FLOOR)}% "
                 f"({int(math.ceil(RECALL_FAR_FLOOR * n_far))}/{n_far})"),
    }

    # ---- plug-in diagnostics (within-checkpoint; descriptive) ----
    plugs_out = {}
    for (arm, plug), pev in plug_evs.items():
        key = f"{arm}@{plug}"
        rec = {"summaries": {fam: pev["families"][fam]["summary"] for fam in p8.FAMILIES}}
        for fam in ("recall_far", "cloze_open", "cloze_mc", "recall_near"):
            pt = sc.paired_primary_test(_fams_rows(evs[arm], fam), _fams_rows(pev, fam),
                                        field="correct", cluster_key="book", n_boot=int(N_BOOT),
                                        seed=1234)
            rec[f"{fam}_learned_vs_plug"] = {"top1": pt}
        lb = p8.cont_pair_test(_fams_rows(evs[arm], "lm_block"),
                               _fams_rows(pev, "lm_block"), field="bpb", n_boot=int(N_BOOT))
        rec["lm_block_learned_vs_plug"] = {"mean_diff_bpb": lb["mean_diff"],
                                           "ci": lb["cluster_bootstrap_ci"]}
        pt = rec["recall_far_learned_vs_plug"]["top1"]
        rec["recall_far_plug_loses"] = bool(pt["diff_pp"] > 0 and
                                            pt["cluster_bootstrap_pooled_ci_pp"][0] > 0)
        plugs_out[key] = rec
    res["plugs"] = plugs_out

    # ---- old read-only context refs ----
    res["old_readonly_refs"] = _old_refs_context(budget)

    # ---- retention guard ----
    ret = {}
    for arm in ARMS:
        lm = p8.cont_pair_test(_fams_rows(evs[arm], "lm_block"),
                               _fams_rows(evs[PLAIN], "lm_block"), field="bpb",
                               n_boot=int(N_BOOT))
        lm_harm = bool(lm["cluster_bootstrap_ci"][0] > 0.0 and lm["mean_diff"] > 0.0)
        harm_fams = [fam for fam in ("cloze_open", "cloze_mc", "recall_near")
                     if others[fam].get(arm, {}).get("harm", False)]
        ret[arm] = {
            "lm_block_bpb_diff_vs_plain": lm["mean_diff"],
            "lm_block_ci": lm["cluster_bootstrap_ci"], "lm_block_harm": lm_harm,
            "harm_families": harm_fams, "healthy": bool(not lm_harm and not harm_fams),
        }
    res["retention_guard"] = ret

    # ---- fast gate (pre-registered) ----
    gate = {"criteria": {
        "i_all_completed_finite_loss_decreased": None,
        "ii_capture_mechanism_engaged": None,
        "iii_objective_001_language_sanity": None,
        "iv_audit_ok": None}, "arms": {}}
    old_ref_bpb = (res["old_readonly_refs"]["arms"].get(PLAIN_REF, {}) or {}).get("lm_block_bpb")
    for arm in ARMS:
        tr = res["arms"][arm]["train"]
        hist = [h for h in (_read_json(train_dir(budget, arm) / "train.json").get("history", [])
                            if (train_dir(budget, arm) / "train.json").exists() else [])
                if "loss" in h]
        ok_tr = bool(tr and tr.get("completed") and tr.get("step") == tr.get("target_steps") and
                     hist and math.isfinite(hist[-1]["loss"]) and
                     hist[-1]["ce_ntp"] < hist[0]["ce_ntp"])
        gate["arms"][arm] = {
            "completed": bool(tr and tr.get("completed")),
            "step": (tr or {}).get("step"), "tail_ce_ntp": hist[-1]["ce_ntp"] if hist else None,
            "first_ce_ntp": hist[0]["ce_ntp"] if hist else None,
            "tail_loss": hist[-1]["loss"] if hist else None,
            "tail_ce_ep": hist[-1].get("ce_ep") if hist else None,
            "finite_decreasing": ok_tr,
        }
    cap_diag = res["arms"][PRIMARY]["train_diagnostics_tail"] or {}
    off_diag = res["arms"][CAPTURE_OFF]["train_diagnostics_tail"] or {}
    mech_ok = bool(
        (cap_diag.get("Lengram.slow_w2_norm", 0.0) or 0.0) > 0.0 and
        (cap_diag.get("Lengram.bank_active", 0.0) or 0.0) >= 1.0 and
        GATE_OPEN_MIN < (cap_diag.get("Lengram.read_gate", 0.0) or 0.0) < GATE_SAT_MAX and
        float(off_diag.get("Lengram.slow_w2_norm", 1.0)) == 0.0)
    gate["capture_tail"] = cap_diag
    gate["capture_off_tail"] = off_diag
    gate["criteria"]["ii_capture_mechanism_engaged"] = mech_ok
    p0_bpb = evs[PLAIN]["families"]["lm_block"]["summary"]["bpb"]
    obj_sanity = bool(old_ref_bpb is None or p0_bpb <= float(old_ref_bpb) + FAST_BPB_TOL)
    gate["criteria"]["iii_objective_001_language_sanity"] = obj_sanity
    gate["e8_p0_obj001_lm_block_bpb"] = p0_bpb
    gate["old_ref_2l_p0_lm_block_bpb"] = old_ref_bpb
    gate["fast_bpb_tol"] = FAST_BPB_TOL
    gate["criteria"]["i_all_completed_finite_loss_decreased"] = all(
        v["finite_decreasing"] for v in gate["arms"].values())
    audit_ok = False
    if AUDIT_PATH.exists():
        try:
            audit_ok = bool(_read_json(AUDIT_PATH).get("all_ok", False))
        except Exception:
            audit_ok = False
    gate["criteria"]["iv_audit_ok"] = audit_ok
    gate["all_objective_applied"] = all(res["arms"][a]["objective_matches"] for a in ARMS)
    gate["passed"] = bool(all(bool(v) for v in gate["criteria"].values()) and
                          gate["all_objective_applied"])
    res["fast_gate"] = gate

    # ---- pre-registered reading rules ----
    def _clr(a, b):
        return bool(rfam[f"{a}_vs_{b}"]["cleared_gain"])

    r_a = _clr(PRIMARY, CAPTURE_OFF)
    r_b = _clr(PRIMARY, PLAIN)
    r_d = _clr(CAPTURE_OFF, PLAIN)
    l_a = bool(lfam[f"{PRIMARY}_vs_{CAPTURE_OFF}"]["cleared_non_inferior"])
    l_b = bool(lfam[f"{PRIMARY}_vs_{PLAIN}"]["cleared_non_inferior"])
    l_c = bool(lfam[f"{PRIMARY}_vs_{DENSE}"]["cleared_non_inferior"])
    lang_harm = bool(
        lfam[f"{PRIMARY}_vs_{PLAIN}"]["harm"] or
        any(others[fam].get(PRIMARY, {}).get("harm", False)
            for fam in ("cloze_open", "cloze_mc", "recall_near")))
    bpb_p0 = evs[PLAIN]["families"]["lm_block"]["summary"]["bpb"]
    objective_recovered = bool(bpb_p0 < LANG_RECOVERY_BPB_MAX)
    retention_ok = bool(ret[PRIMARY]["healthy"])
    audit_ok2 = bool(gate["criteria"]["iv_audit_ok"])
    if not objective_recovered:
        reading = "LANGUAGE_OBJECTIVE_DID_NOT_RECOVER"
    elif lang_harm:
        reading = "CAPTURE_HARM_LANGUAGE"
    elif r_a and r_b and l_a and l_b and retention_ok and audit_ok2:
        reading = "CAPTURE_LANGUAGE_CANDIDATE_RECIPE"
    elif r_a and not r_b:
        reading = "CAPTURE_GAIN_VS_OFF_ONLY"
    elif r_d and not r_a:
        reading = "BANK_ONLY_GAIN_NO_SLOW"
    elif not r_a:
        reading = "CAPTURE_ABLATION_NULL_NEGATIVE"
    else:
        reading = "CAPTURE_PARTIAL_UNCLEARED"
    if not audit_ok2:
        reading += "_AUDIT_NOT_OK"
    detail = {
        "R-A_capture_gt_capture_off_recall_far_cleared": r_a,
        "R-B_capture_gt_plain_recall_far_cleared": r_b,
        "R-C_capture_gt_dense_recall_far_cleared": _clr(PRIMARY, DENSE),
        "R-D_capture_off_gt_plain_recall_far_cleared": r_d,
        "L-A_ni_capture_vs_capture_off_bpb": l_a, "L-B_ni_capture_vs_plain_bpb": l_b,
        "L-C_ni_capture_vs_dense_bpb": l_c,
        "language_harm": lang_harm, "objective_recovered_bpb_p0": objective_recovered,
        "bpb_p0": bpb_p0, "bpb_recovery_max": LANG_RECOVERY_BPB_MAX,
        "retention_guard_healthy_capture": retention_ok, "audit_ok": audit_ok2,
        "capture_recall_far_acc": evs[PRIMARY]["families"]["recall_far"]["summary"]["acc"],
        "plain_recall_far_acc": evs[PLAIN]["families"]["recall_far"]["summary"]["acc"],
    }
    res["reading"] = reading
    res["reading_detail"] = detail
    res["falsification"] = {
        "rule": ("capture improves recall_far(top-1) over e8-capture-off AND plain e8-p0-obj001 "
                 "(both CIs exclude 0, Holm m=4 McNemar p<.05, acc >= 5% floor) without hurting "
                 "language (lm_block BPB non-inferior at +0.02 margin vs capture-off and plain; "
                 "no cloze_open/cloze_mc/recall_near harm vs plain) and retention guard healthy "
                 "-> CAPTURE_LANGUAGE_CANDIDATE_RECIPE (candidate for a subsequent 6L/8k port "
                 "only; do NOT start 6L here). If capture-off matches capture (R-A not cleared) "
                 "-> CAPTURE_ABLATION_NULL_NEGATIVE (record honestly and stop). If "
                 "e8-p0-obj001 lm_block BPB >= 2.09935 (old 6L lambda=1.0 compromised level) "
                 "-> LANGUAGE_OBJECTIVE_DID_NOT_RECOVER."),
    }
    res["verdict"] = {
        "budget_verdict": ("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE" if budget == FAST else
                           "SINGLE_SEED_PILOT_PRE_REGISTERED"),
        "fast_gate_passed": gate["passed"],
        "fast_verdict": ("FAST_GATE_PASSED_RUN_FULL_ON_RENTAL" if gate["passed"] else
                         "TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED"),
        "reading": reading,
        "scientific_verdict_if_full_budget": reading,
        "reading_scope": (
            "the reading string is the pre-registered FULL-budget rule applied mechanically to "
            "this budget's statistics; at the 300-step fast budget (1.23M tokens) it is NOT "
            "evidential (protocol section 6: fast reports the same statistics descriptively) "
            "— in particular the full-budget recovery floor 2.09935 BPB is the old 6L "
            "lambda_ep=1.0 compromised level and is unreachable by design for a 2L/300-step "
            "smoke (fast p0 lm_block BPB 2.276 is far below the old 2L lambda=1.0 fast ref "
            "2.631)"),
        "detail": detail,
        "policy": ("fast = pre-registered local gate only (non-evidential); full 140M arms run "
                   "ONLY on a rented cheaper (8 GB) GPU by the operator via rental_e8_run.sh; "
                   "no 6L/8k work here."),
    }
    res = _jsonable(res)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = render_results_md(res, evs)
    out_md.write_text(md, encoding="utf-8")
    print(f"[p8-2l-e8-summarize] budget={budget} reading={reading} fast_gate={gate['passed']} "
          f"wrote {out_json.name} + {out_md.name}", flush=True)
    return res


def render_results_md(res, evs):
    L = []
    A = L.append
    b = res["budget_spec"]
    A(f"# E8 — 2L/8k language test of the E3c capture-gated engram + repaired objective "
      f"(λ_ep={LAM_EP}) — {res['budget']} budget results (card `{CARD}`)")
    A("")
    A(f"Evidence label: **{res['evidence_label']}**")
    A("")
    A(f"- budget: {b['steps']} steps × {b['tokens_per_step']:,} tokens = "
      f"{b['tokens_total']:,} tokens/arm; warmup {b['warmup']}; seed {res['seed']}")
    A(f"- objective: `{res['objective']['loss_formula']}`")
    A(f"- reading: **`{res['verdict']['reading']}`** · fast gate passed: "
      f"`{res['verdict']['fast_gate_passed']}` ({res['verdict']['fast_verdict']})")
    if res.get("budget") == FAST:
        A("- NOTE: at the 300-step fast budget the reading string is the full-budget rule "
          "applied mechanically and is **NOT evidential** (`FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE`); "
          "the full-budget recovery floor 2.09935 BPB is the old 6L lambda_ep=1.0 compromised "
          "level and is unreachable for a 1.23M-token 2L smoke. Fast p0 lm_block BPB 2.276 vs "
          "the old 2L lambda_ep=1.0 fast reference 2.631 = the repaired objective improves the "
          "2L language baseline; the capture-vs-capture-off recall_far comparison is a tie at "
          "fast (see below) and the fast gate, not this string, decides on the full rental run.")
    A(f"- protocol: `{res['protocol']}` · evidence: `{res['evidence_label']}`")
    A("")
    A("## Arms")
    A("")
    A("| arm | role | kind | params | added | FLOPs/tok | recall_far | lm_block BPB | "
      "val NLL | train s | tok/s | peak VRAM MB |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in res["arms_in_summary"]:
        r = res["arms"][arm]
        s = r["summaries"]
        v = r["val"] or {}
        tr = r["train"] or {}
        A(f"| `{arm}` | {r['role']} | {r['kind']} | {r['params']:,} | {r['added_params']:,} | "
          f"{r['flops_per_token']['total']:,} | {s['recall_far']['acc']:.4f} "
          f"({s['recall_far']['correct']}/{s['recall_far']['n']}) | "
          f"{s['lm_block']['bpb']:.5f} | {v.get('val_nll', float('nan')):.4f} | "
          f"{tr.get('train_seconds')} | {tr.get('tok_per_s')} | {tr.get('peak_vram_mib')} |")
    A("")
    A("## All frozen 8k dev ruler families (frozen v1 sha `013f9f75d411f01f`, 696 tasks)")
    A("")
    A("| arm | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 |")
    A("|---|---|---|---|---|---|---|")
    for arm in res["arms_in_summary"]:
        s = res["arms"][arm]["summaries"]
        A(f"| `{arm}` | {s['cloze_open']['acc']:.4f} | {s['cloze_mc']['acc']:.4f} | "
          f"{s['recall_far']['acc']:.4f} | {s['recall_near']['acc']:.4f} | "
          f"{s['lm_block']['bpb']:.5f} | {s['lm_block']['top1']:.4f} |")
    A("")
    A("## Recall family — `recall_far` span-exact top-1 (Holm m=4, floor ≥ 5%)")
    A("")
    A("| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | direction |")
    A("|---|---|---|---|---|---|---|---|")
    for k, r in res["recall_family"]["comparisons"].items():
        pt = r["top1"]
        A(f"| {r['label']} | {pt['diff_pp']:+.2f} | "
          f"{_fmt_ci(pt['cluster_bootstrap_pooled_ci_pp'])} | {_fmt_ci(pt['task_bootstrap_ci_pp'])} | "
          f"{pt['mcnemar_exact_p']:.4g} | {r['holm_adjusted_p']:.4g} | {r['cleared_gain']} | "
          f"{r['direction']} |")
    A("")
    A("## Language-health family — `lm_block` BPB (non-inferiority margin +0.02 BPB)")
    A("")
    A("| key | BPB(a) | BPB(b) | diff | block-bootstrap 95% CI | NI cleared | harm |")
    A("|---|---|---|---|---|---|---|")
    for k, r in res["lm_family"]["comparisons"].items():
        A(f"| {r['label']} | {r['bpb_a']:.5f} | {r['bpb_b']:.5f} | {r['mean_diff_bpb']:+.5f} | "
          f"{_fmt_ci(r['ci_block_bootstrap'])} | {r['cleared_non_inferior']} | {r['harm']} |")
    A("")
    A("## No-harm families vs plain (Holm m=3 within family)")
    A("")
    for fam, recs in res["other_families_vs_plain"]["families"].items():
        A(f"- **{fam}**:")
        for arm, r in recs.items():
            pt = r["top1"]
            A(f"  - `{arm}` vs `{res['other_families_vs_plain']['comparator']}`: "
              f"diff {pt['diff_pp']:+.2f} pp, cluster CI "
              f"{_fmt_ci(pt['cluster_bootstrap_pooled_ci_pp'])}, McNemar p "
              f"{pt['mcnemar_exact_p']:.4g}, Holm p {r['holm_adjusted_p']:.4g}, "
              f"harm={r['harm']}, gain={r['gain']}")
    A("")
    A("## Plug-in diagnostics (within-checkpoint; descriptive)")
    A("")
    if res["plugs"]:
        A("| arm@plug | recall_far | lm_block BPB | recall_far learned−plug diff pp | McNemar p | "
          "plug loses (recall_far) |")
        A("|---|---|---|---|---|---|")
        for k, r in res["plugs"].items():
            pt = r["recall_far_learned_vs_plug"]["top1"]
            A(f"| `{k}` | {r['summaries']['recall_far']['acc']:.4f} | "
              f"{r['summaries']['lm_block']['bpb']:.5f} | {pt['diff_pp']:+.2f} | "
              f"{pt['mcnemar_exact_p']:.4g} | {r['recall_far_plug_loses']} |")
    else:
        A("(no plug-in evals found)")
    A("")
    A("## Retention guard")
    A("")
    for arm in res["arms_in_summary"]:
        r = res["retention_guard"][arm]
        A(f"- `{arm}`: healthy={r['healthy']} lm_block_bpb_diff_vs_plain="
          f"{r['lm_block_bpb_diff_vs_plain']:+.5f} CI {_fmt_ci(r['lm_block_ci'])} "
          f"harm_families={r['harm_families']}")
    A("")
    A("## Old read-only λ_ep=1.0 2L/8k references (context only; same fast budget only)")
    A("")
    for arm, a in res["old_readonly_refs"]["arms"].items():
        A(f"- `{arm}` (read-only): recall_far {a['recall_far_acc']:.4f}, lm_block BPB "
          f"{a['lm_block_bpb']:.5f}, val NLL {a['val_nll']}, params {a['params']:,}")
    A(f"- old-ref sha checks ok: "
      f"{all(v['ok'] for v in res['old_readonly_refs']['sha_checks'].values())}")
    A("")
    A("## Fast gate (pre-registered)")
    A("")
    for k, v in res["fast_gate"]["criteria"].items():
        A(f"- {k}: `{v}`")
    A(f"- objective applied (λ_ep={LAM_EP} in all 4 arms): `{res['fast_gate']['all_objective_applied']}`")
    A(f"- e8-p0-obj001 lm_block BPB {res['fast_gate']['e8_p0_obj001_lm_block_bpb']:.5f} vs old "
      f"2l-p0 λ=1.0 fast ref {res['fast_gate']['old_ref_2l_p0_lm_block_bpb']} + tol "
      f"{res['fast_gate']['fast_bpb_tol']}")
    A("")
    A("## Train diagnostics tail (last 25% of logged steps; exact training fast-path flags)")
    A("")
    for arm in ENGRAM_ARMS:
        d = (res["arms"].get(arm) or {}).get("train_diagnostics_tail") or {}
        keys = ["Lengram.read_gate", "Lengram.read_s_max", "Lengram.bank_active",
                "Lengram.write_novelty", "Lengram.write_alloc_frac", "Lengram.n_writes",
                "Lengram.n_dropped", "Lengram.n_captures", "Lengram.slow_w2_norm",
                "Lengram.cap_tag_norm", "Lengram.cap_decay", "Lengram.tau_norm",
                "Lengram.e_norm"]
        A(f"- `{arm}`: " + ", ".join(f"{k.split('.',1)[1]}={d.get(k)}" for k in keys if k in d))
    A("")
    A("## Reading rules (pre-registered)")
    A("")
    A(res["falsification"]["rule"])
    A("")
    return "\n".join(L) + "\n"


# ====================================================================== sanity
def _tiny_batch(step=0):
    win = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    return mm, win["steps_data"][step], eps, step


def _engram_grads(model):
    return {n: (None if p.grad is None else float(p.grad.detach().abs().max()))
            for n, p in model.engram.named_parameters()}


def sanity_cmd(args=None):
    dev = torch.device("cpu")
    mm, win_row, eps, step = _tiny_batch(0)
    out = {"schema": "plastic_8k_2l_e8_sanity_v1", "created_utc": now_utc(), "card_e8": CARD,
           "device": "cpu", "tiny": True}
    # 1) builds + one full step each: finite loss, loss decrease over 3 AdamW steps
    steps = {}
    for arm in ARMS:
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
        losses = []
        for s in range(3):
            opt.zero_grad(set_to_none=True)
            loss, info = e8_step_loss(model, mm, win_row, eps, step, dev)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(round(float(loss), 6))
        steps[arm] = {"losses": losses, "decreased": bool(losses[-1] < losses[0]),
                      "finite": bool(all(math.isfinite(x) for x in losses)),
                      "params": model.num_params(), "added": model.n_added_params()}
        if arm == PRIMARY:
            out["capture_engram_grads_step"] = _engram_grads(model)
        if arm == DENSE:
            out["p1_fastweight_grads_nonzero"] = all(
                p.grad is not None and float(p.grad.abs().max()) > 0
                for p in model.plastic.parameters())
    out["arms_3step"] = steps
    # 2) capture mechanism on a real episode (tiny, full forward, no fast-path flags)
    m_cap, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    m_off, _ = build_model(CAPTURE_OFF, tiny=True, seed=SEED, device=dev)
    m_p0, _ = build_model(PLAIN, tiny=True, seed=SEED, device=dev)
    sx, lpos, sgold = p8.make_episode_stream(mm, eps, 0)
    ids = torch.from_numpy(sx).unsqueeze(0)

    def _run_ep(m, flags=None):
        state = None
        lg, sts = [], []
        for c in range(EP_CHUNKS):
            lg_c, _h, state, ls = m.forward_chunk(ids[:, c * CTX:(c + 1) * CTX], state=state,
                                                  flags=flags)
            lg.append(lg_c)
            sts.append(ls.get("engram"))
        return lg, sts, state

    with torch.no_grad():
        lg_c, st_c, end_c = _run_ep(m_cap)
        lg_o, st_o, end_o = _run_ep(m_off)
        lg_p, _, _ = _run_ep(m_p0)
        lg_f, _, _ = _run_ep(m_cap, flags={"fast": "off"})
        lg_s, _, _ = _run_ep(m_cap, flags={"slow": "off"})
    out["mechanism"] = {
        "captures_chunks": [st_c[c]["n_captures"] for c in range(EP_CHUNKS)],
        "w2_norm_by_chunk": [round(float(st_c[c]["slow_w2_norm"]), 6) for c in range(EP_CHUNKS)],
        "capture_off_w2_norm_by_chunk": [round(float(st_o[c]["slow_w2_norm"]), 6)
                                         for c in range(EP_CHUNKS)],
        "chunk0_logits_capture_vs_off_maxdiff": float((lg_c[0] - lg_o[0]).abs().max()),
        "chunk0_logits_capture_vs_p0_maxdiff": float((lg_c[0] - lg_p[0]).abs().max()),
        "chunk1plus_logits_capture_vs_off_maxdiff": [float((lg_c[c] - lg_o[c]).abs().max())
                                                     for c in range(1, EP_CHUNKS)],
        "chunk1plus_logits_fast_off_vs_default_maxdiff": [float((lg_f[c] - lg_c[c]).abs().max())
                                                          for c in range(1, EP_CHUNKS)],
        "chunk1plus_logits_slow_off_vs_default_maxdiff": [float((lg_s[c] - lg_c[c]).abs().max())
                                                          for c in range(1, EP_CHUNKS)],
        "capture_off_chunk0_vs_p0_maxdiff": float((lg_o[0] - lg_p[0]).abs().max()),
        "read_gate_by_chunk": [round(float(st_c[c].get("read_gate", 0.0)), 6)
                               for c in range(EP_CHUNKS)],
        "n_alloc_chunk0": st_c[0]["n_alloc"], "n_overwrite_chunk0": st_c[0]["n_overwrite"],
        "n_dropped_chunk0": st_c[0]["n_dropped"],
    }
    out["mechanism"]["ok"] = bool(
        out["mechanism"]["captures_chunks"] == [0, 1, 2, 3] and
        abs(out["mechanism"]["w2_norm_by_chunk"][0]) == 0.0 and
        out["mechanism"]["w2_norm_by_chunk"][1] > 0.0 and
        all(v == 0.0 for v in out["mechanism"]["capture_off_w2_norm_by_chunk"]) and
        out["mechanism"]["chunk0_logits_capture_vs_off_maxdiff"] == 0.0 and
        out["mechanism"]["chunk0_logits_capture_vs_p0_maxdiff"] == 0.0 and
        all(v > 0 for v in out["mechanism"]["chunk1plus_logits_capture_vs_off_maxdiff"]) and
        out["mechanism"]["capture_off_chunk0_vs_p0_maxdiff"] == 0.0)
    # 3) slow-term isolation (fast off -> zero engram param grads; equal to out_detach)
    m_cap.train()
    grads = {}
    for tag, fl in (("fast_off", {"fast": "off"}), ("fast_off_detach",
                                                    {"fast": "off", "out_detach": True}),
                    ("slow_off", {"slow": "off"})):
        m_cap.zero_grad(set_to_none=True)
        state = None
        for c in range(EP_CHUNKS):
            lg_c, _h, state, _ls = m_cap.forward_chunk(ids[:, c * CTX:(c + 1) * CTX],
                                                       state=state, flags=fl)
        lg_c.float().pow(2).mean().backward()
        grads[tag] = _engram_grads(m_cap)
    fo = grads["fast_off"]
    fo_z = all((v is None or v == 0.0) for v in fo.values())
    eq = all(abs((fo[k] or 0.0) - (grads["fast_off_detach"][k] or 0.0)) == 0.0 for k in fo)
    fro = grads["slow_off"]
    need_nz = ["w_k.weight", "w_v.weight", "cleanup.weight", "w_out.weight"]
    nz_ok = all((fro.get(k) or 0.0) > 0 for k in need_nz)
    # slow readout tensor itself has no autograd graph
    q = torch.randn(4, m_cap.engram.dk, requires_grad=True)
    gte = torch.rand(4, requires_grad=True)
    w2 = torch.randn(4, m_cap.engram.slow_rank, m_cap.engram.dv, requires_grad=True)
    rs, rs_raw = m_cap.engram.slow_readout(q, gte, w2)
    out["gradient_path"] = {
        "fast_off_engram_grads": fo, "fast_off_all_zero": bool(fo_z),
        "fast_off_equals_out_detach": bool(eq),
        "slow_off_engram_grads": fro, "slow_off_fast_tensors_nonzero": bool(nz_ok),
        "slow_off_slow_scale_grad": fro.get("slow_scale"),
        "slow_readout_requires_grad": bool(rs.requires_grad or rs_raw.requires_grad),
    }
    out["gradient_path"]["ok"] = bool(fo_z and eq and nz_ok and
                                      not out["gradient_path"]["slow_readout_requires_grad"])
    # 4) objective linearity / parent equivalence (tiny)
    m0, _ = build_model(PLAIN, tiny=True, seed=SEED, device=dev)
    m0.train()
    lin = {}
    for lam in (0.0, 0.01, 0.1, 1.0):
        m0.zero_grad(set_to_none=True)
        loss, info = e8_step_loss(m0, mm, win_row, eps, step, dev, lam_ep=lam)
        lin[str(lam)] = {"loss": float(loss), "ce_ntp": info["ce_ntp"], "ce_ep": info["ce_ep"],
                         "ok": bool(abs(float(loss) - (info["ce_ntp"] + lam * info["ce_ep"])) < 1e-5)}
    m0.zero_grad(set_to_none=True)
    l8, i8 = e8_step_loss(m0, mm, win_row, eps, step, dev, lam_ep=1.0, auto_skip=False)
    l8.backward()
    g8 = {n: p.grad.detach().clone() for n, p in m0.named_parameters() if p.grad is not None}
    m0.zero_grad(set_to_none=True)
    lp, ip = p8.train_step_loss(m0, mm, win_row, eps, step, dev)
    lp.backward()
    gp = {n: p.grad.detach().clone() for n, p in m0.named_parameters() if p.grad is not None}
    gdiff = max(float((g8[n] - gp[n]).abs().max()) for n in g8 if n in gp) if g8 else 0.0
    out["objective"] = {
        "linearity": lin,
        "parent_equiv_lam1": {"e8_loss": float(l8), "parent_loss": float(lp),
                              "abs_diff": abs(float(l8) - float(lp)),
                              "max_grad_diff": gdiff},
    }
    out["objective"]["ok"] = bool(all(v["ok"] for v in lin.values()) and
                                  abs(float(l8) - float(lp)) < 1e-5 and gdiff < 1e-5)
    # 5) training fast-path equivalence (auto_skip vs full forward) on tiny engram model
    mc2, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    mc2.train()
    def _step_grads(auto):
        mc2.zero_grad(set_to_none=True)
        l, _i = e8_step_loss(mc2, mm, win_row, eps, step, dev, auto_skip=auto)
        l.backward()
        return float(l), {n: (None if p.grad is None else p.grad.detach().clone())
                          for n, p in mc2.named_parameters()}
    la, ga = _step_grads(True)
    lb_, gb = _step_grads(False)
    gmax = max((0.0 if ga[n] is None else float((ga[n] - gb[n]).abs().max()))
               for n in ga if (ga[n] is None) == (gb[n] is None))
    out["fast_path_equivalence"] = {"loss_auto": la, "loss_full": lb_, "max_grad_diff": gmax,
                                    "ok": bool(abs(la - lb_) < 1e-6 and gmax < 1e-6)}
    # 6) bank write fast path (CPU-side exact sequential loop + last-write value gather) vs
    #    the on-device sequential reference loop (tiny)
    mc3, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    mc3.eval()
    with torch.no_grad():
        lg_v, _, end_v = _run_ep(mc3)
        mc3v = mc3
        state = None
        lg_r = []
        for c in range(EP_CHUNKS):
            lg_c, _h, state, _ls = mc3v.forward_chunk(ids[:, c * CTX:(c + 1) * CTX], state=state,
                                                      flags={"seq_ref": True})
            lg_r.append(lg_c)
    ldiff = max(float((a - b).abs().max()) for a, b in zip(lg_v, lg_r))
    sdiff = max(float((end_v["engram"][k] - state["engram"][k]).abs().max())
                for k in ("keys", "vals", "occ", "w2", "e", "tau"))
    out["fastpath_bank_vs_seq_ref"] = {
        "max_logit_diff": ldiff, "max_state_diff": sdiff,
        "keys_bitwise_equal": bool(torch.equal(end_v["engram"]["keys"],
                                               state["engram"]["keys"])),
        "vals_bitwise_equal": bool(torch.equal(end_v["engram"]["vals"],
                                               state["engram"]["vals"])),
        "occ_bitwise_equal": bool(torch.equal(end_v["engram"]["occ"],
                                              state["engram"]["occ"])),
        "ok": bool(ldiff < 1e-4 and sdiff < 1e-4)}
    # 6b) fast-path vs reference gradients (tiny, default forward + CE on all episode logits)
    mc3b, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    mc3b.train()
    gb = {}
    for tag, fl in (("fast", None), ("ref", {"seq_ref": True})):
        mc3b.zero_grad(set_to_none=True)
        st = None
        for c in range(EP_CHUNKS):
            lg_c, _h, st, _ls = mc3b.forward_chunk(ids[:, c * CTX:(c + 1) * CTX], state=st,
                                                   flags=fl)
        (lg_c.float().pow(2).mean()).backward()
        gb[tag] = {n: (None if p.grad is None else p.grad.detach().clone())
                   for n, p in mc3b.named_parameters()}
    gdiff_fp = max((0.0 if gb["fast"][n] is None else
                    float((gb["fast"][n] - gb["ref"][n]).abs().max()))
                   for n in gb["fast"])
    out["fastpath_grad_vs_seq_ref"] = {
        "max_grad_diff": gdiff_fp,
        "w_v_grad_fast": (None if gb["fast"]["engram.w_v.weight"] is None else
                          float(gb["fast"]["engram.w_v.weight"].abs().max())),
        "w_v_grad_ref": (None if gb["ref"]["engram.w_v.weight"] is None else
                         float(gb["ref"]["engram.w_v.weight"].abs().max())),
        "ok": bool(gdiff_fp < 1e-4)}
    out["all_ok"] = bool(all(v["decreased"] and v["finite"] for v in steps.values()) and
                         out["mechanism"]["ok"] and out["gradient_path"]["ok"] and
                         out["objective"]["ok"] and out["fast_path_equivalence"]["ok"] and
                         out["fastpath_bank_vs_seq_ref"]["ok"] and
                         out["fastpath_grad_vs_seq_ref"]["ok"])
    ART.mkdir(parents=True, exist_ok=True)
    SANITY_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e8-sanity] all_ok={out['all_ok']} mechanism={out['mechanism']['ok']} "
          f"gradpath={out['gradient_path']['ok']} objective={out['objective']['ok']} "
          f"fastpath={out['fast_path_equivalence']['ok']} "
          f"fp_vs_seq={out['fastpath_bank_vs_seq_ref']['ok']} "
          f"fp_grad={out['fastpath_grad_vs_seq_ref']['ok']} "
          f"wrote {SANITY_PATH}", flush=True)
    if not out["all_ok"]:
        raise RuntimeError(f"E8 sanity failed: {json.dumps(_jsonable(out))[:2000]}")
    return out


# ====================================================================== probe
def _probe_calc() -> dict:
    """No-state / predictability probe over eval-only frozen-plan episodes (no model).

    Episodes [PROBE_EP_START, PROBE_EP_START+PROBE_EP_N) are outside both the fast prefix
    (0..599) and the full prefix (0..68,357) of the frozen 1,024-token masked-recall plan.
    """
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    n_ep = int(len(eps["off"]))
    if PROBE_EP_START + PROBE_EP_N > n_ep:
        raise RuntimeError("probe range outside frozen episode plan")
    # global most-frequent token over a fixed slice of train.bin
    head = np.asarray(mm[:2_000_000], dtype=np.int64)
    glob_top = int(np.bincount(head, minlength=VOCAB).argmax())
    rows = []
    for i in range(PROBE_EP_START, PROBE_EP_START + PROBE_EP_N):
        sx, lpos, sgold = p8.make_episode_stream(mm, eps, i)
        kind = int(eps["kind"][i])
        p = int(eps["p"][i])
        L = int(eps["L"][i])
        q = int(eps["q"][i])
        g0 = int(sgold[0])
        seq = np.asarray(sx, dtype=np.int64)
        fin_start = (EP_CHUNKS - 1) * CTX
        # in-chunk predictors using only the final 256-token chunk before loss pos
        preds = []
        for pos, g in zip(lpos, sgold):
            prev = int(seq[pos]) if pos >= 0 else -1
            ctx = seq[fin_start:pos + 1]
            # in-chunk bigram: most frequent follower of prev inside final chunk before pos
            hits = np.flatnonzero(ctx[:-1] == prev) if len(ctx) > 1 else np.array([], dtype=int)
            if len(hits):
                fol = ctx[hits + 1]
                pred_bi = int(np.bincount(fol, minlength=VOCAB).argmax())
            else:
                pred_bi = int(np.bincount(ctx, minlength=VOCAB).argmax()) if len(ctx) else glob_top
            pred_uni = int(np.bincount(ctx, minlength=VOCAB).argmax()) if len(ctx) else glob_top
            preds.append({
                "gold": int(g), "in_chunk_bigram": int(pred_bi == int(g)),
                "in_chunk_unigram": int(pred_uni == int(g)),
                "marginal": int(glob_top == int(g)),
            })
        in_chunk_occ = bool(p >= fin_start and p + L <= q)
        rows.append({
            "idx": int(i), "kind": kind, "L": L, "q": q, "p": p,
            "gold_first": g0,
            "earlier_occurrence_available": bool(p >= 0),
            "earlier_occurrence_in_final_chunk": in_chunk_occ,
            "gold_first_in_final_chunk_before_q": bool(g0 in set(seq[fin_start:q].tolist())),
            **{f"q{j}_{k}": v for j, pr in enumerate(preds) for k, v in pr.items() if k != "gold"},
            "n_q": len(preds),
            "q_all_bigram": int(all(pr["in_chunk_bigram"] for pr in preds)),
            "q_all_unigram": int(all(pr["in_chunk_unigram"] for pr in preds)),
        })

    def agg(rs):
        if not rs:
            return {}
        n = len(rs)
        nq = sum(r["n_q"] for r in rs)
        return {
            "n_episodes": n,
            "n_queries": nq,
            "gold_len_hist": {str(k): int(sum(1 for r in rs if r["L"] == k))
                              for k in sorted({r["L"] for r in rs})},
            "earlier_occurrence_available_frac": round(float(np.mean([r["earlier_occurrence_available"] for r in rs])), 4),
            "earlier_occurrence_in_final_chunk_frac": round(float(np.mean([r["earlier_occurrence_in_final_chunk"] for r in rs])), 4),
            "earlier_occurrence_cross_chunk_frac": round(float(np.mean([not r["earlier_occurrence_in_final_chunk"] for r in rs])), 4),
            "gold_first_in_final_chunk_before_q_frac": round(float(np.mean([r["gold_first_in_final_chunk_before_q"] for r in rs])), 4),
            "in_chunk_bigram_top1": round(float(np.mean([r["q_all_bigram"] for r in rs])), 4),
            "in_chunk_unigram_top1": round(float(np.mean([r["q_all_unigram"] for r in rs])), 4),
            "marginal_top1": round(float(np.mean([r["q0_marginal"] for r in rs])), 4),
        }

    out = {
        "schema": "plastic_8k_2l_e8_probe_v1", "created_utc": now_utc(), "card_e8": CARD,
        "probe_ep_start": PROBE_EP_START, "probe_ep_n": PROBE_EP_N,
        "note": ("eval-only frozen-plan episodes outside the fast (0..599) and full "
                 "(0..68,357) training prefixes; no-state predictors use only the final "
                 "256-token chunk; gold = masked literal span (frozen plan)"),
        "global_most_frequent_token": glob_top,
        "overall": agg(rows),
        "long": agg([r for r in rows if r["kind"] == 0]),
        "short": agg([r for r in rows if r["kind"] == 1]),
        "rows": rows,
    }
    return out


def probe_cmd(args=None):
    out = _probe_calc()
    ART.mkdir(parents=True, exist_ok=True)
    PROBE_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e8-probe] overall={out['overall']} wrote {PROBE_PATH}", flush=True)
    return out


# ====================================================================== audit
def check_parents() -> dict:
    out = {"schema": "e8_parents_v1", "card_e8": CARD, "files": {}, "ok": True, "problems": []}
    for relp, sha_exp in PARENT_SHA256.items():
        got = sha_or_none(ROOT / relp)
        ok = (got == sha_exp)
        out["files"][relp] = {"expected": sha_exp, "got": got, "ok": bool(ok)}
        if not ok:
            out["problems"].append(f"parent hash mismatch {relp}: {got} != {sha_exp}")
    out["ok"] = len(out["problems"]) == 0
    return out


def check_frozen() -> dict:
    out = {"schema": "e8_frozen_v1", "card_e8": CARD, "files": {}, "ok": True, "problems": []}
    for relp, sha_exp in FROZEN_SHA256.items():
        got = sha_or_none(ROOT / relp)
        ok = (got == sha_exp)
        out["files"][relp] = {"expected": sha_exp, "got": got, "ok": bool(ok)}
        if not ok:
            out["problems"].append(f"frozen asset hash mismatch {relp}: {got} != {sha_exp}")
    meta = _read_json(p8.DEV_META)
    out["dev_tasks_sha_matches_meta"] = bool(meta.get("tasks_sha256") == FROZEN_V1_TASKS_SHA)
    out["frozen_v1_tasks_sha256"] = FROZEN_V1_TASKS_SHA
    out["frozen_v1_unchanged"] = bool(sha_or_none(p8.DEV_TASKS) == FROZEN_V1_TASKS_SHA)
    out["ok"] = bool(out["ok"] and out["dev_tasks_sha_matches_meta"] and out["frozen_v1_unchanged"])
    return out


def _grad_nonzero_map(model):
    g = {}
    for n, p in model.named_parameters():
        g[n] = None if p.grad is None else float(p.grad.detach().abs().max())
    return g


def _engram_grad_nonzero(model):
    return {n: (None if p.grad is None else float(p.grad.detach().abs().max()))
            for n, p in model.engram.named_parameters()}


def audit_cmd(args=None):
    t0 = time.time()
    out = {"schema": "plastic_8k_2l_e8_audit_v1", "created_utc": now_utc(), "card_e8": CARD,
           "parent_e3_card": PARENT_E3_CARD, "parent_e3c_card": PARENT_E3C_CARD,
           "objective": OBJECTIVE_SPEC, "mapping_spec": mapping_spec(),
           "efficiency_spec": efficiency_spec()}
    problems = []

    def chk(cond, msg):
        if not cond:
            problems.append(msg)
        return bool(cond)

    # ---- 1) constants ----
    out["constants"] = {
        "lam_ep": LAM_EP, "tokens_per_step": TOKENS_PER_STEP, "ntp_slots": NTP_SLOTS,
        "ep_slots": EP_SLOTS, "ep_len": EP_LEN, "ep_chunks": EP_CHUNKS,
        "fast_steps": BUDGETS[FAST]["steps"], "full_steps": BUDGETS[FULL]["steps"],
        "full_tokens_total": BUDGETS[FULL]["tokens_total"], "seed": SEED,
        "engram_geometry": {"dk": EN_DK, "kwta": EN_KWTA, "dv": EN_DV, "n_slots": EN_SLOTS,
                            "topk_read": EN_TOPK_READ, "temp": EN_TEMP, "cleanup_k": EN_CLEANUP_K,
                            "gate_hidden": EN_GATE_HIDDEN, "slow_rank": EN_SLOW_RANK,
                            "tau_alloc": EN_TAU_ALLOC},
        "capture_constants_match_e3c": bool(
            (CS_TAU_E, CS_WINDOW, CS_TAU_SLOW, CS_IND_KAPPA, CS_IND_THETA, CS_ETA_E,
             CS_ETA_CAPTURE, SLOW_READ_AMP, SLOW_SCALE_INIT)
            == (e3c.CS_TAU_E, e3c.CS_WINDOW, e3c.CS_TAU_SLOW, e3c.CS_IND_KAPPA, e3c.CS_IND_THETA,
                e3c.CS_ETA_E, e3c.CS_ETA_CAPTURE, e3c.SLOW_READ_AMP, e3c.SLOW_SCALE_INIT)),
        "write_positions_per_chunk": CTX - 1, "read_positions_per_chunk": CTX,
        "boundary_positions": [CTX, 2 * CTX, 3 * CTX],
        "boundary_capture_decay": round(math.exp(-1.0 / CS_WINDOW), 6),
    }
    chk(LAM_EP == 0.01 and BUDGETS[FULL]["steps"] == 34179 and
        BUDGETS[FULL]["tokens_total"] == 139997184 and TOKENS_PER_STEP == 4096,
        "constants mismatch")
    chk((EN_DK, EN_KWTA, EN_DV, EN_SLOTS, EN_TOPK_READ, EN_TEMP, EN_CLEANUP_K) ==
        (512, 16, 64, 32, 2, 0.1, 3), "engram geometry mismatch")
    chk(out["constants"]["capture_constants_match_e3c"], "capture constants differ from E3c")

    # ---- 2) frozen assets + parents + old refs ----
    out["frozen"] = check_frozen()
    out["parents"] = check_parents()
    out["old_refs"] = _old_refs_context(FAST)
    chk(out["frozen"]["ok"], "frozen asset check failed")
    chk(out["parents"]["ok"], "parent hash check failed")
    chk(all(v["ok"] for v in out["old_refs"]["sha_checks"].values()), "old ref sha mismatch")
    chk(out["old_refs"]["values_match_expected"], "old ref values mismatch")

    # ---- 3) leakage: fresh fast prefix + hash-verified parent full-prefix audit ----
    eps = p8.load_episodes()
    win = p8.load_windows()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    sh = p8.heldout_shingles()
    _, boundaries = p8.load_boundaries()
    fast_steps = BUDGETS[FAST]["steps"]
    hit_ntp = n_ntp = hit_ep = n_ep = bad = 0
    for step in win["steps_data"][:fast_steps]:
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
    for i in range(fast_steps * EP_SLOTS):
        n_ep += 1
        off = int(eps["off"][i])
        arr = np.asarray(mm[off:off + EP_LEN], dtype=np.uint64)
        if p8._has_hit(sh, p8.window_hashes(arr, p8.SHINGLE_K)):
            hit_ep += 1
    parent_leak = _read_json(ROOT / "runs" / "plastic_8k_2l" / "leakage_2l.json")
    pfl = parent_leak["budgets"][FULL]
    out["leakage"] = {
        "fast_prefix_fresh": {"steps": fast_steps, "n_windows_checked": n_ntp,
                              "n_windows_with_heldout_shingle": hit_ntp,
                              "n_episode_streams_checked": n_ep,
                              "n_episode_streams_with_heldout_shingle": hit_ep,
                              "n_anchor_boundary_violations": bad},
        "full_prefix_readonly_parent_audit": {
            "source": "runs/plastic_8k_2l/leakage_2l.json (sha-verified)",
            "steps": BUDGETS[FULL]["steps"], "n_windows_checked": pfl["n_windows_checked"],
            "n_windows_with_heldout_shingle": pfl["n_windows_with_heldout_shingle"],
            "n_episode_streams_checked": pfl["n_episode_streams_checked"],
            "n_episode_streams_with_heldout_shingle": pfl["n_episode_streams_with_heldout_shingle"],
            "n_anchor_boundary_violations": pfl["n_anchor_boundary_violations"],
            "note": ("identical frozen windows/episodes plan and identical full prefix (34,179 "
                     "steps); verified sha + values, not recomputed")},
        "fast_prefix_zero": bool(hit_ntp == 0 and hit_ep == 0 and bad == 0),
        "full_prefix_zero": bool(pfl["n_windows_with_heldout_shingle"] == 0 and
                                 pfl["n_episode_streams_with_heldout_shingle"] == 0 and
                                 pfl["n_anchor_boundary_violations"] == 0),
    }
    chk(out["leakage"]["fast_prefix_zero"], "fast-prefix leakage/boundary hit")
    chk(out["leakage"]["full_prefix_zero"], "full-prefix leakage/boundary hit")

    # ---- 4) probe + probe/train stream disjointness ----
    probe = _probe_calc()
    full_ep = BUDGETS[FULL]["steps"] * EP_SLOTS
    probe_offs = set(int(x) for x in eps["off"][PROBE_EP_START:PROBE_EP_START + PROBE_EP_N])
    train_offs = set(int(x) for x in eps["off"][:full_ep])
    overlap = len(probe_offs & train_offs)
    out["probe"] = {"overall": probe["overall"], "long": probe["long"], "short": probe["short"],
                    "probe_ep_start": PROBE_EP_START, "probe_ep_n": PROBE_EP_N,
                    "overlap_with_full_train_prefix": int(overlap),
                    "no_state_predictors_below_25pct": bool(
                        probe["overall"]["in_chunk_bigram_top1"] <= 0.25 and
                        probe["overall"]["in_chunk_unigram_top1"] <= 0.25 and
                        probe["overall"]["marginal_top1"] <= 0.25),
                    "cross_chunk_occurrence_frac_overall": probe["overall"]["earlier_occurrence_cross_chunk_frac"]}
    chk(overlap == 0, "probe episodes overlap training prefix")
    chk(out["probe"]["no_state_predictors_below_25pct"], "no-state probe predictor >= 25%")

    # ---- 5) params / efficiency ----
    eff_ok = {}
    built = {}
    for arm in ARMS:
        m, cfg = build_model(arm, tiny=False, seed=SEED, device="cpu")
        built[arm] = m
        b = analytic_param_breakdown(arm)
        eff_ok[arm] = {
            "built_params": m.num_params(), "analytic_total": b["total"],
            "built_added": m.n_added_params(),
            "analytic_added": b.get("engram", b.get("plastic", 0)),
            "ok": bool(m.num_params() == b["total"] == ARM_SPECS[arm]["params"] and
                       m.n_added_params() == ARM_SPECS[arm]["added_params"]),
        }
        chk(eff_ok[arm]["ok"], f"param accounting mismatch {arm}")
    eff = efficiency_spec()
    chk(eff["engram_added_params"] == 280106 and eff["engram_total_params"] == 7066922 and
        eff["dense_parent_added_params"] == 787984 and eff["dense_parent_total_params"] == 7574800,
        "efficiency spec mismatch")
    chk(eff["engram_added_flops_per_token"] > 0, "engram flops not positive")
    out["efficiency"] = {"arms": eff_ok, "spec": eff,
                         "flops_per_token_by_arm": {a: flops_per_token(a)["total"] for a in ARMS},
                         "dense_added_over_bank_ratio": eff["dense_added_params_over_bank_ratio"]}

    # ---- 6) init equality ----
    sd = {a: built[a].state_dict() for a in ARMS}
    bb_cap = {k: v for k, v in sd[PRIMARY].items() if not k.startswith("engram.")}
    bb_off = {k: v for k, v in sd[CAPTURE_OFF].items() if not k.startswith("engram.")}
    bb_p0 = {k: v for k, v in sd[PLAIN].items() if not k.startswith("engram.")}
    # note: p1 has plastic.* extra keys
    bb_p0_sub = {k: v for k, v in bb_p0.items()}
    equal_backbone = all(
        torch.equal(bb_cap[k], bb_off[k]) and torch.equal(bb_cap[k], bb_p0_sub[k])
        for k in bb_cap if k in bb_p0_sub)
    equal_engram = all(torch.equal(sd[PRIMARY][k], sd[CAPTURE_OFF][k]) for k in sd[PRIMARY])
    m2_p0, _ = m2.build_model(PLAIN_REF, seed=SEED)
    m2_p1, _ = m2.build_model(DENSE_REF, seed=SEED)
    p0_ident = all(torch.equal(sd[PLAIN][k], v) for k, v in m2_p0.state_dict().items())
    p1_ident = all(torch.equal(sd[DENSE][k], v) for k, v in m2_p1.state_dict().items())
    out["init_equality"] = {
        "capture_backbone_equals_off": bool(equal_backbone),
        "capture_all_params_equal_off": bool(equal_engram),
        "p0_arm_equals_m2_2l_p0": bool(p0_ident),
        "p1_arm_equals_m2_2l_p1": bool(p1_ident),
    }
    chk(equal_backbone and equal_engram and p0_ident and p1_ident, "init equality failed")
    del built, m2_p0, m2_p1

    # ---- 7) gradient-path / capture-invariance / language-mechanism audit (tiny) ----
    dev = torch.device("cpu")
    mm_, win_row, eps_, step = _tiny_batch(0)
    sx, lpos, sgold = p8.make_episode_stream(mm_, eps_, 0)
    ids = torch.from_numpy(sx).unsqueeze(0)

    def _ep_forward(model, flags=None, per_chunk_flags=None):
        state = None
        lg, sts = [], []
        for c in range(EP_CHUNKS):
            fl = per_chunk_flags[c] if per_chunk_flags else flags
            lg_c, _h, state, ls = model.forward_chunk(ids[:, c * CTX:(c + 1) * CTX],
                                                      state=state, flags=fl)
            lg.append(lg_c)
            sts.append(ls.get("engram"))
        return lg, sts, state

    mc, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    mo, _ = build_model(CAPTURE_OFF, tiny=True, seed=SEED, device=dev)
    mp, _ = build_model(PLAIN, tiny=True, seed=SEED, device=dev)
    # capture bank invariance (C1): keys/vals/occ/e/tau identical to capture-off; w2 differs
    with torch.no_grad():
        lg_c, st_c, end_c = _ep_forward(mc)
        lg_o, st_o, end_o = _ep_forward(mo)
        lg_p, st_p, end_p = _ep_forward(mp)
        per_chunk_inv = []
        state_c = state_o = None
        for c in range(EP_CHUNKS):
            lc, _, state_c, lsc = mc.forward_chunk(ids[:, c * CTX:(c + 1) * CTX], state=state_c)
            lo, _, state_o, lso = mo.forward_chunk(ids[:, c * CTX:(c + 1) * CTX], state=state_o)
            e_c, e_o = state_c["engram"], state_o["engram"]
            per_chunk_inv.append({
                "chunk": c,
                "keys_equal": bool(torch.equal(e_c["keys"], e_o["keys"])),
                "vals_equal": bool(torch.equal(e_c["vals"], e_o["vals"])),
                "occ_equal": bool(torch.equal(e_c["occ"], e_o["occ"])),
                "e_equal": bool(torch.equal(e_c["e"], e_o["e"])),
                "tau_equal": bool(torch.equal(e_c["tau"], e_o["tau"])),
                "w2_norm_capture": float(e_c["w2"].norm()),
                "w2_norm_off": float(e_o["w2"].norm()),
            })
    c1_ok = all(r["keys_equal"] and r["vals_equal"] and r["occ_equal"] and r["e_equal"] and
                r["tau_equal"] and r["w2_norm_off"] == 0.0 for r in per_chunk_inv) and \
        per_chunk_inv[0]["w2_norm_capture"] == 0.0 and \
        all(r["w2_norm_capture"] > 0 for r in per_chunk_inv[1:])
    # C2/C3 gradient isolation on a CE loss over the episode (full reads)
    grads = {}
    for tag, fl in (("fast_off", {"fast": "off"}),
                    ("fast_off_out_detach", {"fast": "off", "out_detach": True}),
                    ("slow_off", {"slow": "off"}), ("default", None)):
        mc.zero_grad(set_to_none=True)
        state = None
        for c in range(EP_CHUNKS):
            lg_cg, _h, state, _ls = mc.forward_chunk(ids[:, c * CTX:(c + 1) * CTX], state=state,
                                                     flags=fl)
        loss = lg_cg.float().pow(2).mean()
        loss.backward()
        grads[tag] = _engram_grad_nonzero(mc)
    c2_zero = all((v is None or v == 0.0) for v in grads["fast_off"].values())
    c2_eq = all(abs((grads["fast_off"][k] or 0.0) - (grads["fast_off_out_detach"][k] or 0.0)) == 0.0
                for k in grads["fast_off"])
    c3_nz = all((grads["slow_off"].get(k) or 0.0) > 0.0 for k in
                ("w_k.weight", "w_v.weight", "cleanup.weight", "gate_mlp.2.bias",
                 "gate_mlp.2.weight", "w_out.weight"))
    c3_ss = grads["slow_off"].get("slow_scale")
    q = torch.randn(4, mc.engram.dk, requires_grad=True)
    gte = torch.rand(4, requires_grad=True)
    w2 = torch.randn(4, mc.engram.slow_rank, mc.engram.dv, requires_grad=True)
    rs, rs_raw = mc.engram.slow_readout(q, gte, w2)
    out["gradient_path"] = {
        "C1_capture_bank_invariance": {"per_chunk": per_chunk_inv, "ok": bool(c1_ok)},
        "C2_slow_term_zero_gradient": {
            "fast_off_engram_grads": grads["fast_off"], "all_zero": bool(c2_zero),
            "equals_out_detach_grads": bool(c2_eq),
            "slow_readout_requires_grad": bool(rs.requires_grad or rs_raw.requires_grad),
            "ok": bool(c2_zero and c2_eq and not (rs.requires_grad or rs_raw.requires_grad))},
        "C3_fast_term_gradients": {"slow_off_engram_grads": grads["slow_off"],
                                   "fast_tensors_nonzero": bool(c3_nz),
                                   "slow_scale_grad": c3_ss, "ok": bool(c3_nz and c3_ss is None)},
    }
    chk(c1_ok, "C1 capture bank invariance failed")
    chk(out["gradient_path"]["C2_slow_term_zero_gradient"]["ok"], "C2 slow-term isolation failed")
    chk(out["gradient_path"]["C3_fast_term_gradients"]["ok"], "C3 fast-term gradients failed")

    # language mechanism audit
    with torch.no_grad():
        lg_fo, _, _ = _ep_forward(mc, flags={"fast": "off"})
        lg_so, _, _ = _ep_forward(mc, flags={"slow": "off"})
        lg_go, _, _ = _ep_forward(mc, flags={"gate": "off"})
        # stateoff: state reset at every chunk (chunk-local fresh forwards)
        lg_sr = []
        for c in range(EP_CHUNKS):
            l_, _h, _st, _ls = mc.forward_chunk(ids[:, c * CTX:(c + 1) * CTX], state=None)
            lg_sr.append(l_)
    # fresh_no_read equivalence on a fresh single chunk
    with torch.no_grad():
        x256 = ids[:, :CTX]
        l_full, _, _, _ = mc(x256, state=None)
        l_fnr, _, _, _ = mc(x256, state=None, flags={"fresh_no_read": True})
        l_plain, _, _, _ = mp(x256, state=None)
    mech = {
        "captures_by_chunk": [st_c[c]["n_captures"] for c in range(EP_CHUNKS)],
        "n_alloc_chunk0": st_c[0]["n_alloc"], "n_overwrite_chunk0": st_c[0]["n_overwrite"],
        "n_dropped_chunk0": st_c[0]["n_dropped"], "n_writes_chunk0": st_c[0]["n_writes"],
        "writes_per_chunk_expected": CTX - 1,
        "read_rows_frac_valid_chunk0": st_c[0].get("read_rows_frac_valid"),
        "read_gate_chunk0": (st_c[0].get("read_gate") or 0.0),
        "read_gate_chunk1": st_c[1].get("read_gate"),
        "cap_decay_chunk1": st_c[1].get("cap_decay"),
        "chunk0_logits_capture_vs_off_maxdiff": float((lg_c[0] - lg_o[0]).abs().max()),
        "chunk0_logits_capture_vs_plain_maxdiff": float((lg_c[0] - lg_p[0]).abs().max()),
        "chunk1plus_logits_capture_vs_off_maxdiff": [float((lg_c[c] - lg_o[c]).abs().max())
                                                     for c in range(1, EP_CHUNKS)],
        "chunk1plus_logits_fast_off_vs_default_maxdiff": [float((lg_fo[c] - lg_c[c]).abs().max())
                                                          for c in range(1, EP_CHUNKS)],
        "chunk1plus_logits_slow_off_vs_default_maxdiff": [float((lg_so[c] - lg_c[c]).abs().max())
                                                          for c in range(1, EP_CHUNKS)],
        "chunk1plus_logits_gate_off_vs_default_maxdiff": [float((lg_go[c] - lg_c[c]).abs().max())
                                                          for c in range(1, EP_CHUNKS)],
        "stateoff_chunk1plus_vs_plain_maxdiff": [float((lg_sr[c] - lg_p[c]).abs().max())
                                                 for c in range(1, EP_CHUNKS)],
        "fresh_no_read_vs_full_maxdiff": float((l_full - l_fnr).abs().max()),
        "empty_bank_vs_plain_maxdiff": float((l_full - l_plain).abs().max()),
    }
    mech["n_events_chunk0"] = int(mech["n_writes_chunk0"] + mech["n_dropped_chunk0"])
    mech["ok"] = bool(
        mech["captures_by_chunk"] == [0, 1, 2, 3] and
        mech["n_events_chunk0"] == CTX - 1 and
        mech["n_alloc_chunk0"] > 0 and mech["n_overwrite_chunk0"] > 0 and
        mech["n_dropped_chunk0"] > 0 and
        mech["n_alloc_chunk0"] + mech["n_overwrite_chunk0"] == mech["n_writes_chunk0"] and
        mech["read_rows_frac_valid_chunk0"] == 0.0 and
        mech["read_gate_chunk0"] == 0.0 and
        GATE_OPEN_MIN < mech["read_gate_chunk1"] < GATE_SAT_MAX and
        abs(mech["cap_decay_chunk1"] - math.exp(-1.0 / CS_WINDOW)) < 1e-5 and
        mech["chunk0_logits_capture_vs_off_maxdiff"] == 0.0 and
        mech["chunk0_logits_capture_vs_plain_maxdiff"] == 0.0 and
        all(v > 0 for v in mech["chunk1plus_logits_capture_vs_off_maxdiff"]) and
        all(v > 0 for v in mech["chunk1plus_logits_slow_off_vs_default_maxdiff"]) and
        all(v == 0.0 for v in mech["stateoff_chunk1plus_vs_plain_maxdiff"]) and
        mech["fresh_no_read_vs_full_maxdiff"] == 0.0 and
        mech["empty_bank_vs_plain_maxdiff"] == 0.0)
    out["language_mechanism"] = mech
    chk(mech["ok"], "language mechanism audit failed")

    # ---- 8) objective audit (tiny, real step 0 batch) ----
    out["objective_audit"] = {}
    m0, _ = build_model(PLAIN, tiny=True, seed=SEED, device=dev)
    m0.train()
    lin = {}
    for lam in (0.0, 0.01, 0.1, 1.0):
        m0.zero_grad(set_to_none=True)
        l, inf = e8_step_loss(m0, mm_, win_row, eps_, step, dev, lam_ep=lam)
        lin[str(lam)] = {"loss": float(l), "ce_ntp": inf["ce_ntp"], "ce_ep": inf["ce_ep"],
                         "ok": bool(abs(float(l) - (inf["ce_ntp"] + lam * inf["ce_ep"])) < 1e-5)}
    m0.zero_grad(set_to_none=True)
    l8, _i8 = e8_step_loss(m0, mm_, win_row, eps_, step, dev, lam_ep=1.0, auto_skip=False)
    l8.backward()
    g8 = {n: p.grad.detach().clone() for n, p in m0.named_parameters() if p.grad is not None}
    m0.zero_grad(set_to_none=True)
    lp, _ip = p8.train_step_loss(m0, mm_, win_row, eps_, step, dev)
    lp.backward()
    gp = {n: p.grad.detach().clone() for n, p in m0.named_parameters() if p.grad is not None}
    gdiff = max((0.0 if n not in gp else float((g8[n] - gp[n]).abs().max())) for n in g8)
    m0.zero_grad(set_to_none=True)
    l0, _i0 = e8_step_loss(m0, mm_, win_row, eps_, step, dev, lam_ep=0.0)
    l0.backward()
    g0 = {n: p.grad.detach().clone() for n, p in m0.named_parameters() if p.grad is not None}
    m0.zero_grad(set_to_none=True)
    l001, _i001 = e8_step_loss(m0, mm_, win_row, eps_, step, dev, lam_ep=0.01, auto_skip=False)
    l001.backward()
    g001 = {n: p.grad.detach().clone() for n, p in m0.named_parameters() if p.grad is not None}
    ep_flow = max(float((g001[n] - g0[n]).abs().max()) for n in g0)
    out["objective_audit"] = {
        "linearity": lin,
        "parent_equiv_lam1": {"e8_loss": float(l8), "parent_loss": float(lp),
                              "abs_diff": abs(float(l8) - float(lp)), "max_grad_diff": gdiff},
        "episode_gradient_flows_at_lam001": {"max_grad_diff_vs_lam0": ep_flow,
                                             "nonzero": bool(ep_flow > 0.0)},
    }
    out["objective_audit"]["ok"] = bool(
        all(v["ok"] for v in lin.values()) and abs(float(l8) - float(lp)) < 1e-5 and
        gdiff < 1e-5 and ep_flow > 0.0)
    chk(out["objective_audit"]["ok"], "objective audit failed")

    # ---- 9) training fast-path audit (auto_skip vs full; tiny engram) ----
    mc4, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    mc4.train()
    def _sg(auto):
        mc4.zero_grad(set_to_none=True)
        l, _i = e8_step_loss(mc4, mm_, win_row, eps_, step, dev, auto_skip=auto)
        l.backward()
        return float(l), {n: (None if p.grad is None else p.grad.detach().clone())
                          for n, p in mc4.named_parameters()}
    la, ga = _sg(True)
    lb2, gb2 = _sg(False)
    gmax = max((0.0 if ga[n] is None else float((ga[n] - gb2[n]).abs().max()))
               for n in ga if (ga[n] is None) == (gb2[n] is None))
    out["training_fast_path"] = {"loss_auto": la, "loss_full": lb2, "max_grad_diff": gmax,
                                 "ok": bool(abs(la - lb2) < 1e-6 and gmax < 1e-6)}
    chk(out["training_fast_path"]["ok"], "training fast-path equivalence failed")

    # ---- 9b) bank-write fast path (CPU exact sequential loop) vs on-device sequential ref ----
    mc5, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    mc5.train()
    def _sg_ref(fl):
        mc5.zero_grad(set_to_none=True)
        l, _i = e8_step_loss(mc5, mm_, win_row, eps_, step, dev, auto_skip=False, flags=fl)
        l.backward()
        return float(l), {n: (None if p.grad is None else p.grad.detach().clone())
                          for n, p in mc5.named_parameters()}
    lf_, gf_ = _sg_ref(None)
    lr_, gr_ = _sg_ref({"seq_ref": True})
    gmax_ref = max((0.0 if gf_[n] is None else float((gf_[n] - gr_[n]).abs().max()))
                   for n in gf_ if (gf_[n] is None) == (gr_[n] is None))
    same_support = all((gf_[n] is None) == (gr_[n] is None) for n in gf_)
    out["fastpath_vs_seq_ref"] = {
        "loss_fast": lf_, "loss_seq_ref": lr_, "abs_loss_diff": abs(lf_ - lr_),
        "max_grad_diff": gmax_ref, "grad_support_equal": bool(same_support),
        "ok": bool(abs(lf_ - lr_) < 1e-5 and gmax_ref < 1e-4 and same_support)}
    chk(out["fastpath_vs_seq_ref"]["ok"], "fastpath vs seq_ref equivalence failed")

    # ---- 10) training trajectory audit (tiny, 2 AdamW steps) ----
    m_a, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    m_b, _ = build_model(CAPTURE_OFF, tiny=True, seed=SEED, device=dev)
    m_c, _ = build_model(PLAIN, tiny=True, seed=SEED, device=dev)
    init_a = {n: p.detach().clone() for n, p in m_a.named_parameters()}
    loss_hist = {a: [] for a in ("cap", "off", "p0")}
    for m, key in ((m_a, "cap"), (m_b, "off"), (m_c, "p0")):
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
        for s in range(2):
            opt.zero_grad(set_to_none=True)
            l, _i = e8_step_loss(m, mm_, win_row, eps_, step, dev)
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            loss_hist[key].append(round(float(l), 6))
    pdiff_ab = max(float((p.detach() - m_b.state_dict()[n]).abs().max())
                   for n, p in m_a.named_parameters() if n in m_b.state_dict())
    pchg_a = max(float((p.detach() - init_a[n]).abs().max())
                 for n, p in m_a.named_parameters())
    out["training_trajectory"] = {
        "steps": 2, "loss_history": loss_hist,
        "capture_vs_capture_off_params_maxdiff_after_2_steps": pdiff_ab,
        "capture_params_changed_max_from_init": pchg_a,
        "capture_params_differ_from_capture_off": bool(pdiff_ab > 0.0),
        "ok": bool(all(math.isfinite(x) for h in loss_hist.values() for x in h) and
                   pdiff_ab > 0.0 and pchg_a > 0.0 and loss_hist["cap"][-1] < loss_hist["cap"][0]),
    }
    chk(out["training_trajectory"]["ok"], "training trajectory audit failed")

    # ---- 11) own files + verdict ----
    out["own_files_sha256"] = {
        "module": sha_or_none(ROOT / MODULE),
        "protocol": sha_or_none(ROOT / PROTOCOL),
        "config": sha_or_none(CONFIG_MIRROR),
        "tests": sha_or_none(ROOT / "tests" / "test_plastic_8k_2l_e8.py"),
    }
    out["problems"] = problems
    out["all_ok"] = bool(len(problems) == 0)
    out["elapsed_s"] = round(time.time() - t0, 1)
    ART.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[p8-2l-e8-audit] all_ok={out['all_ok']} problems={problems} "
          f"({out['elapsed_s']}s) wrote {AUDIT_PATH}", flush=True)
    if not out["all_ok"]:
        raise RuntimeError(f"E8 audit failed: {problems}")
    return out


# ====================================================================== snapshot (full)
def snapshot_full_cmd(args=None):
    FULL_SNAP_DIR.mkdir(parents=True, exist_ok=True)
    man_path = FULL_SNAP_DIR / "snapshot_manifest.json"
    if man_path.exists() and not getattr(args, "force", False):
        print(f"[p8-2l-e8-snapshot] exists, skipping {man_path}", flush=True)
        return _read_json(man_path)
    for src, dst in ((ROOT / MODULE, FULL_SNAP_DIR / f"code_snapshot_{MODULE}"),
                     (ROOT / PROTOCOL, FULL_SNAP_DIR / f"code_snapshot_{PROTOCOL}"),
                     (CONFIG_MIRROR, FULL_SNAP_DIR / "code_snapshot_configs_plastic_8k_2l_e8.json")):
        if src.exists():
            dst.write_bytes(src.read_bytes())
    man = {
        "schema": "plastic_8k_2l_e8_full_snapshot_v1", "created_utc": now_utc(), "card_e8": CARD,
        "label": EVIDENCE_LABEL[FULL], "budget": budget_spec(FULL),
        "objective": OBJECTIVE_SPEC, "mapping_spec": mapping_spec(),
        "arms": {a: ARM_SPECS[a] for a in ARMS},
        "module_sha256": sha_or_none(ROOT / MODULE),
        "protocol_sha256": sha_or_none(ROOT / PROTOCOL),
        "config_sha256": sha_or_none(CONFIG_MIRROR),
        "parents_ok": check_parents()["ok"], "frozen_ok": check_frozen()["ok"],
        "note": ("isolated full-budget snapshot written BEFORE any full-budget training; full "
                 "training refuses to start unless this manifest exists and the module sha and "
                 "budget constants match; full runs only on the operator's rented GPU."),
    }
    man_path.write_text(json.dumps(_jsonable(man), indent=1), encoding="utf-8")
    print(f"[p8-2l-e8-snapshot] wrote {man_path}", flush=True)
    return man


def check_full_snapshot():
    man_path = FULL_SNAP_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError(f"missing full snapshot manifest {man_path}; run "
                           f"`plastic_8k_2l_e8.py snapshot-full` before full training")
    man = _read_json(man_path)
    cur = sha_or_none(ROOT / MODULE)
    if man.get("module_sha256") != cur:
        raise RuntimeError(f"module sha changed since snapshot ({man.get('module_sha256')} != {cur})")
    if int(man["budget"]["steps"]) != BUDGETS[FULL]["steps"] or \
            int(man["budget"]["tokens_total"]) != BUDGETS[FULL]["tokens_total"]:
        raise RuntimeError("full budget constants differ from snapshot manifest")
    return man


# ====================================================================== smoke / layout / config
def smoke_cmd(args=None):
    dev = p8.device_of(getattr(args, "device", None))
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    mm, win = None, None
    win_data = p8.load_windows()
    eps = p8.load_episodes()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    rows = {}
    for arm in ARMS:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model, cfg = build_model(arm, tiny=False, seed=SEED, device=dev)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)
        times, losses = [], []
        t_start = time.time()
        for s in range(4):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                enabled=dev.type == "cuda"):
                loss, info = e8_step_loss(model, mm, win_data["steps_data"][s], eps, s, dev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
            opt.step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times.append(round(time.time() - t0, 4))
            losses.append(round(float(loss), 5))
        steady = float(np.mean(times[1:]))
        peak = (int(torch.cuda.max_memory_allocated()) / 1048576.0) if dev.type == "cuda" else None
        rec = {"schema": "plastic_8k_2l_e8_smoke_v1", "created_utc": now_utc(), "card_e8": CARD,
               "arm": arm, "device": str(dev), "step_times_s": times, "steady_step_s": round(steady, 4),
               "tokens_per_s": round(TOKENS_PER_STEP / max(steady, 1e-9), 1),
               "losses": losses, "peak_vram_mb": None if peak is None else round(peak, 1),
               "full_train_est_hours": round(steady * BUDGETS[FULL]["steps"] / 3600.0, 2),
               "n_params": model.num_params(), "n_added_params": model.n_added_params()}
        (SMOKE_DIR / f"smoke_{arm}.json").write_text(json.dumps(_jsonable(rec), indent=1),
                                                     encoding="utf-8")
        rows[arm] = rec
        print(f"[p8-2l-e8-smoke] {arm} steady={rec['steady_step_s']}s/tok_s={rec['tokens_per_s']} "
              f"peak_vram_mb={rec['peak_vram_mb']} est_full_h={rec['full_train_est_hours']} "
              f"losses={losses}", flush=True)
        del model, opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def layout_table():
    print(f"E8 2L/8k language engram (card {CARD}) — analytic accounting (lambda_ep={LAM_EP})")
    print(f"{'arm':<16}{'kind':<8}{'params':>10}{'added':>9}{'flops/tok':>11}")
    for arm in ARMS:
        b = analytic_param_breakdown(arm)
        f = flops_per_token(arm)
        print(f"{arm:<16}{ARM_SPECS[arm]['kind']:<8}{b['total']:>10,}{b.get('engram', b.get('plastic', 0)):>9,}{f['total']:>11,}")
    eff = efficiency_spec()
    print("efficiency:", json.dumps({k: eff[k] for k in (
        "engram_added_params", "engram_total_params", "dense_parent_added_params",
        "dense_parent_total_params", "engram_added_flops_per_token",
        "engram_added_flops_ratio_vs_plain", "engram_added_flops_ratio_vs_dense_plastic",
        "total_state_floats_episode")}, indent=1))


def dump_config_cmd(args=None):
    cfg = {
        "schema": "plastic_8k_2l_e8_config_v1", "card_e8": CARD,
        "parent_e3_card": PARENT_E3_CARD, "parent_e3c_card": PARENT_E3C_CARD,
        "parent_2l_card": PARENT_2L_CARD, "protocol": PROTOCOL, "module": MODULE,
        "status": "PRE_REGISTERED_BEFORE_ANY_RUN",
        "question": ("2L/8k LANGUAGE test of the E3c capture-gated engram (sparse 32-slot bank, "
                     "boundary capture-gated slow readout) under the repaired objective "
                     "lambda_ep = 0.01, before any 6L/8k port: does e8-capture improve "
                     "recall_far / lm_block BPB over e8-capture-off, plain e8-p0-obj001 and the "
                     "dense plastic parent e8-p1-obj001 without hurting language?"),
        "objective": OBJECTIVE_SPEC, "mapping_spec": mapping_spec(),
        "engram_spec": engram_spec(), "efficiency_spec": efficiency_spec(),
        "arms": {a: {"spec": ARM_SPECS[a], "param_breakdown": analytic_param_breakdown(a),
                     "flops_per_token": flops_per_token(a)} for a in ARMS},
        "budgets": {b: budget_spec(b) for b in (FAST, FULL)},
        "endpoints": {
            "primary_families": ["recall_far span-exact top-1 (232)", "lm_block BPB (29 blocks)"],
            "recall_family": {"holm_m": HOLM_M_RECALL, "floor": RECALL_FAR_FLOOR,
                              "comparisons": [[a, b, l] for a, b, l in RECALL_COMPARISONS]},
            "lm_family": {"holm_m": HOLM_M_LM, "ni_margin_bpb": LANG_NI_MARGIN_BPB,
                          "comparisons": [[a, b, l] for a, b, l in LM_COMPARISONS]},
            "no_harm_families_vs_plain": ["cloze_open", "cloze_mc", "recall_near"],
            "holm_m_harm": HOLM_M_HARM,
            "recovery_floor_bpb": LANG_RECOVERY_BPB_MAX,
            "stats": ("exact two-sided McNemar; 29-book cluster bootstrap pooled 95% CI; "
                      "query/task paired bootstrap 95% CI; N_BOOT=4000 seed 1234; block "
                      "bootstrap 95% CI on lm_block BPB"),
        },
        "fast_gate": {
            "i": "all 4 arms complete 300 steps, finite loss, tail ce_ntp < first ce_ntp",
            "ii": ("e8-capture engaged: capture slow_w2_norm > 0, bank_active >= 1, read_gate in "
                   "(0.05, 0.95); e8-capture-off slow_w2_norm == 0 bitwise"),
            "iii": (f"e8-p0-obj001 lm_block BPB <= old 2l-p0 lambda=1.0 fast ref + {FAST_BPB_TOL}"),
            "iv": "audit all_ok",
        },
        "readings": ["CAPTURE_LANGUAGE_CANDIDATE_RECIPE", "CAPTURE_GAIN_VS_OFF_ONLY",
                     "BANK_ONLY_GAIN_NO_SLOW", "CAPTURE_ABLATION_NULL_NEGATIVE",
                     "CAPTURE_HARM_LANGUAGE", "LANGUAGE_OBJECTIVE_DID_NOT_RECOVER",
                     "CAPTURE_PARTIAL_UNCLEARED"],
        "parent_sha256": PARENT_SHA256, "frozen_sha256": FROZEN_SHA256,
        "old_ref_files_sha256": OLD_REF_FILES_SHA256,
        "old_ref_expected": {f"{a}:{k}": v for (a, k), v in OLD_REF_EXPECTED.items()},
        "probe": {"probe_ep_start": PROBE_EP_START, "probe_ep_n": PROBE_EP_N},
        "policy": ("local: CPU tests + fast 300-step gate only (slices <= 150 s, no local full "
                   "run); full 140M arms only on a rented cheaper (8 GB) GPU operated by the "
                   "user via rental_e8_run.sh + dist/e8_rental_bundle.tgz; no 6L/8k port work; "
                   "worker never rents/pushes; no subagents"),
    }
    CONFIG_MIRROR.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_MIRROR.write_text(json.dumps(_jsonable(cfg), indent=1), encoding="utf-8")
    print(f"[p8-2l-e8-config] wrote {CONFIG_MIRROR}", flush=True)
    return cfg


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(
        description="E8 2L/8k language test of the E3c capture-gated engram + lambda_ep=0.01")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dump-config")
    sub.add_parser("layout")
    p = sub.add_parser("sanity"); p.add_argument("--device", default=None)
    p = sub.add_parser("probe")
    p = sub.add_parser("audit")
    p = sub.add_parser("snapshot-full"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True)
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default=None)
    p = sub.add_parser("val")
    p.add_argument("--arm", required=True)
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True)
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--plug", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("summarize")
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p = sub.add_parser("smoke")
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
    elif args.cmd == "snapshot-full":
        snapshot_full_cmd(args)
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


if __name__ == "__main__":
    main()



