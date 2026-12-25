"""plastic_8k_2l_e5.py — E5: cross-episode systems consolidation + sleep replay/homeostasis
+ schema-consistency testbed on the E3c 2L/8k synthetic associative-recall family.

Card t_16687479. Isolated add-on over the READ-ONLY frozen parents `plastic_8k.py`
(t_b68d52d0), `plastic_8k_2l.py` (t_247094ac), `plastic_8k_2l_e2.py` (t_f70a94e0),
`plastic_8k_2l_e2c.py` (t_7da4e6d9), `plastic_8k_2l_e3.py` (t_ae000ebd; E3), `plastic_8k_2l_e3b.py`
(t_ec1f5139; E3b), `plastic_8k_2l_e3c.py` (t_c4f1e540; E3c) and `plastic_8k_2l_e3d.py`
(t_383c9c26; E3d). Parents are imported READ-ONLY and never modified. Pre-registered in
`plastic_8k_2l_e5_protocol.md` + `configs/plastic_8k_2l_e5.json` BEFORE any fast or
exploratory-mid training or evaluation.

What E5 tests
-------------
E3c/3d kept the slow adapter `w2` PER-EPISODE: each episode started from `w2 = 0`, captured its
own 8 writes at the write->read boundary into `w2` and read it out in the same episode. That
proves fast->slow capture transfer, but not that a slow store PERSISTS across episodes,
accumulates structure, resists interference or benefits from sleep-like replay/homeostasis.

E5 keeps the E3/E3c 2L/8k skeleton, sparse fast engram bank, E4 tag/capture cascade and isolated
unit-amplitude slow readout (r_slow = gate.detach()*normalize((q.detach()@W1)@w2)*1.0; zero slow
term gradient) and changes ONLY the slow-store lifespan / stream structure (0 new parameters):
  * the rank-16 slow store persists across episodes (never reset; per-episode capture adds
    `EP_DECAY * S + eta_capture * tau_now` in sequential stream order);
  * the episode stream has a controllable schema: E5 episodes use BIJECTIVE key->value mappings
    (keys permuted per episode, exactly one pair per key; 8 pairs, 8 values per episode):
      - `consistent` (block-scoped schema): all 8 episodes of a training block (block = 8
        consecutive episodes = one training step) share one fixed bijection, freshly drawn per
        block (`block_mapping(block) = default_rng([TRAIN_SEED, 777, block]).permutation(8)`);
        episodes differ in write/query order and cue noise; mappings never repeat across blocks
        (so the backbone cannot memorize the whole stream);
      - `inconsistent`: every episode uses a fresh uniform random bijection (no schema);
        identical rng draw order -> matched keys/query order/cue noise per episode index;
  * every block of B = 8 episodes (= one training step) a SLEEP step runs on the persistent
    stores: (i) homeostatic downscaling S <- SLEEP_DECAY * S, (ii) prioritised replay of R = 16
    entries from a FIFO replay buffer (capacity 256 write entries) via deterministic
    Gumbel-top-k weighted sampling at equal replay budget.

Arms (4 new, 0 new parameters -> 7,066,922 total, +280,106 added, identical geometry to E3c/E3d):
  e5-cross-consistent   (PRIMARY)   consistent schema stream, persistent slow store, sleep with
                                    CONSISTENCY-prioritised replay + homeostatic downscaling.
  e5-replay-uniform     (CONTROL)   consistent schema stream, sleep with UNIFORM replay +
                                    homeostatic downscaling (equal replay budget R=16/sleep).
  e5-replay-off         (CONTROL)   consistent schema stream, persistent slow store, NO sleep
                                    replay and NO homeostatic downscaling (per-episode capture
                                    decay only).
  e5-cross-inconsistent (CONTROL)   inconsistent (fresh random bijection) stream, same persistent
                                    store + sleep + consistency-prioritised replay as PRIMARY;
                                    schema control for transfer/retention.

Because the slow term sends ZERO CE gradient into every parameter, arms that share a stream have
BITWISE IDENTICAL fast/backbone parameters at every step; only the persistent slow store differs.
The layer therefore maintains a within-simulator sweep of 10 persistent-store policies on the
same online capture records (10,240 buffer floats; not parameters; not new arms):
  off, consistency, uniform, surprise, utility, recency, oldnew (old+new interleaved),
  consistency_nodecay, uniform_nodecay, matched_deranged (uniform selection, cyclically deranged
  value codes). Every replay policy has equal realized replay budget R=16 entries/sleep.

Pre-registered endpoints (see protocol):
  Family S (Holm m=2)  S1 schema transfer: `slow_only_prior` on schema_probe, PRIMARY vs
      `e5-cross-inconsistent` (paired; both CIs exclude 0, exact McNemar Holm p<.05, PRIMARY >=
      25% floor); S2 assimilation speed: same comparison on the 128-episode assimilation probe at
      the early checkpoint (fast step 100 / mid step 1000).
  Family R (Holm m=2)  R1 short-lag old-episode retention benefit of sleep replay (pooled exact
      `slow_only_prior` on pre-registered retention block probes), PRIMARY vs `e5-replay-off`
      (superiority, McNemar Holm, >= 25% floor); R2 sleep non-harm (non-inferiority margin
      -2.0 pp on `slow_only_prior` schema_probe final vs `e5-replay-off`).

Read-only reference arms reused for context only (E5 uses a bijective-mapping variant of the E3
taskbed, so E3/E3b/E3c refs are NOT primary comparators): E3 `2l-p0`, `2l-p1`,
`e3-engram-replay`, `e3-engram-matched`; E3b `e3b-replay-detach`, `e3b-replay-frozen-fast`,
`e3b-replay-signal`; E3c `e3c-capture-slow`, `e3c-capture-learned`, `e3c-capture-off`.

Budgets: fast 300 steps x 4,096 = 1,228,800 tokens (pre-registered smoke/learnability gate;
label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE); exploratory mid 4,883 steps x 4,096 =
20,000,768 tokens (EXPLORATORY, NOT pre-registered, isolated snapshot; only if the fast
learnability gate passes and only on a rental GPU operated by the user).

Subcommands
  refs          verify read-only E3/E3b/E3c reference evals + parent hashes (incl. E3d)
  snapshot-mid  write isolated mid snapshot (hashes + code copy)
  audit         layout/train-dev/probe/leakage + gradient-path + capture + store/replay audits
  probe         no-state predictability probe -> runs/plastic_8k_2l_e5/probe_e5.json
  train         --arm <arm> --budget fast|mid [--resume] [--max-seconds S] [--max-steps N] [--device cuda]
  eval          --arm <arm> --budget ... [--plug ...] [--device cuda]
  summarize     --budget fast|mid -> plastic_8k_2l_e5_results_<budget>.{json,md}
  smoke         4-step GPU smoke per new arm (timing/VRAM) -> runs/plastic_8k_2l_e5/smoke/
  sanity        tiny CPU loss/bank/capture/readout/store/replay checks -> sanity.json
  gradprobe     gradient-path + capture-invariance + slow-readout audit -> gradprobe.json
  layout        analytic param / FLOPs / state table
  dump-config   write configs/plastic_8k_2l_e5.json from module constants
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
import plastic_8k_2l_e3c as e3c  # noqa: E402
import plastic_8k_2l_e3d as e3d  # noqa: E402
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
CARD = "t_16687479"
PARENT_E3_CARD = e3.CARD              # t_ae000ebd
PARENT_E3B_CARD = e3b.CARD            # t_ec1f5139
PARENT_E3C_CARD = e3c.CARD            # t_c4f1e540
PARENT_E3D_CARD = e3d.CARD            # t_383c9c26
PROTOCOL = "plastic_8k_2l_e5_protocol.md"

ART = ROOT / "runs" / "plastic_8k_2l_e5"
FAST_DIR = ART / "fast"
MID_DIR = ART / "exploratory_mid_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e5.json"
PROBE_PATH = ART / "probe_e5.json"
GRADPROBE_PATH = ART / "gradprobe.json"
REFS_PATH = ART / "refs_check.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e5.json"

VOCAB, CTX, D_MODEL, N_LAYERS = e3.VOCAB, e3.CTX, e3.D_MODEL, e3.N_LAYERS
SEED = e3.SEED                        # 20261224
TRAIN_SEED, DEV_SEED, SPLIT_TAGS = e3.TRAIN_SEED, e3.DEV_SEED, e3.SPLIT_TAGS

EP_LEN, EP_CHUNKS, EPISODES_PER_STEP = e3.EP_LEN, e3.EP_CHUNKS, e3.EPISODES_PER_STEP
TOKENS_PER_STEP = e3.TOKENS_PER_STEP
N_PAIRS, Q_PER_EP, Q_LEN = e3.N_PAIRS, e3.Q_PER_EP, e3.Q_LEN
N_KEY_SYMBOLS, N_VAL_SYMBOLS = e3.N_KEY_SYMBOLS, e3.N_VAL_SYMBOLS
KEY_IDS, VALUE_IDS = tuple(e3.KEY_IDS), tuple(e3.VALUE_IDS)
LOSS_LOCAL = e3.LOSS_LOCAL
CUE_MODES = e3.CUE_MODES
PROBE_CONDITIONS = ("true", "noisy_key", "mask_key", "shuffled_memory", "random_write", "no_write")
DEV_CONDITIONS = PROBE_CONDITIONS
PLUG_CONDITIONS = ("slow_only", "fast_only", "gateoff", "slow_only_prior", "capture_off")
DEV_EPISODES, N_BOOT, CHANCE_TOP1 = e3.DEV_EPISODES, e3.N_BOOT, e3.CHANCE_TOP1
WRITE_START, WRITE_END = e3.WRITE_START, e3.WRITE_END

HOLM_M = 2
NI_MARGIN_PP = -2.0
GATE_SELECTIVITY_MAX = 0.25
INFORMATIVE_FLOOR = 0.25

# ---- engram geometry (identical to E3/E3c; read from E3 constants) ----
EN_DK, EN_KWTA, EN_DV = e3.EN_DK, e3.EN_KWTA, e3.EN_DV
EN_SLOTS, EN_TOPK_READ, EN_TEMP, EN_CLEANUP_K = e3.EN_SLOTS, e3.EN_TOPK_READ, e3.EN_TEMP, e3.EN_CLEANUP_K
EN_GATE_HIDDEN, EN_SLOW_RANK = e3.EN_GATE_HIDDEN, e3.EN_SLOW_RANK
EN_W1_STD, EN_TAU_ALLOC, EN_TAU_OVERWRITE = e3.EN_W1_STD, e3.EN_TAU_ALLOC, e3.EN_TAU_OVERWRITE
SLOW_SCALE_INIT = e3.SLOW_SCALE_INIT

# ---- capture cascade constants (identical to E3c) ----
CS_TAU_E = e3c.CS_TAU_E
CS_WINDOW = e3c.CS_WINDOW
CS_TAU_SLOW = e3c.CS_TAU_SLOW
CS_IND_KAPPA = e3c.CS_IND_KAPPA
CS_IND_THETA = e3c.CS_IND_THETA
CS_ETA_E = e3c.CS_ETA_E
CS_ETA_CAPTURE = e3c.CS_ETA_CAPTURE
SLOW_READ_AMP = e3c.SLOW_READ_AMP
BOUNDARY_POS = CTX

# ---- E5 schema / cross-episode / sleep constants (pre-registered; protocol revision v2) ----
SCHEMA_BLOCK_TAG = 777                      # block-scoped schema: mapping(block) permutation


def block_mapping(block: int, split: str = "train") -> np.ndarray:
    """Fixed per-block schema bijection: key-symbol index -> value-symbol index (8 values)."""
    seed = TRAIN_SEED if split == "train" else DEV_SEED
    return np.random.default_rng([int(seed), int(SCHEMA_BLOCK_TAG), int(block)]).permutation(
        N_VAL_SYMBOLS).astype(np.int64)


SCHEMA_PERM = tuple(int(x) for x in block_mapping(0, "train"))   # block-0 schema (example)
assert sorted(SCHEMA_PERM) == list(range(N_VAL_SYMBOLS))
MODES = ("consistent", "inconsistent")
RNAMES = ("consistent", "inconsistent")    # alias
BLOCK_EPISODES = EPISODES_PER_STEP          # 8 episodes = 1 training step = 1 block
EP_DECAY = math.exp(-float(EP_LEN) / CS_TAU_SLOW)   # exp(-512/4096) = 0.8824969 per episode
SLEEP_DECAY = 0.9                           # homeostatic downscaling once per sleep block
R_REPLAY = 16                               # replay entries per sleep (equal budget all policies)
REPLAY_ETA = CS_ETA_CAPTURE / float(R_REPLAY)       # 0.0625 per replayed entry
BUF_CAP = 256                               # replay buffer capacity (write entries; 4 blocks)
POLICIES = ("off", "consistency", "uniform", "surprise", "utility", "recency", "oldnew",
            "consistency_nodecay", "uniform_nodecay", "matched_deranged")
POLICY_INDEX = {p: i for i, p in enumerate(POLICIES)}
POLICY_SEED_OFFSET = {"off": 0, "consistency": 11, "uniform": 12, "surprise": 13, "utility": 14,
                      "recency": 15, "oldnew": 16, "consistency_nodecay": 17,
                      "uniform_nodecay": 18, "matched_deranged": 12}
POLICY_DOWNSCALE = {p: (p not in ("off", "consistency_nodecay", "uniform_nodecay"))
                    for p in POLICIES}
POLICY_REPLAY = {p: (p != "off") for p in POLICIES}
SLEEP_SEED_BASE = 700
PRIORITY_WEIGHT_FLOOR = 0.05
CONSISTENCY_TIE_QUANT = 1.0
RECENCY_BLOCKS_RECENT = 2                   # oldnew: recent pool = current + previous block
META_COLS = ("novelty", "utility", "serial", "block", "key_sym", "val_sym", "write_pos")
N_META = len(META_COLS)
# pre-registered probe / curve / retention blocks
ASSIM_EPISODES = 128                        # assimilation probe set = first 128 dev episodes
CURVE_STEPS = {
    "fast": (25, 50, 100, 150, 200, 250, 300),
    "mid": (25, 50, 100, 250, 500, 1000, 2000, 3000, 4000, 4883),
}
EARLY_STEP = {"fast": 100, "mid": 1000}
# retention: short-lag blocks = (curve step - 2) (evaluated 2 blocks after arrival at the next
# pre-registered curve checkpoint); explicit long-lag blocks listed separately
RETENTION_SHORTLAG_FAST = tuple(s - 2 for s in CURVE_STEPS["fast"])
RETENTION_SHORTLAG_MID = tuple(s - 2 for s in CURVE_STEPS["mid"])
RETENTION_BLOCKS = tuple(sorted(set(
    RETENTION_SHORTLAG_FAST) | set(RETENTION_SHORTLAG_MID) | {
    0, 4, 9, 19, 49, 99, 149, 199, 249, 299, 399, 499, 999, 1999, 2999, 3999, 4882}))
PROBE_BLOCK_RULE = ("schema_probe at checkpoint/eval uses the mapping of the most recent "
                    "completed training block (block = step - 1; same mapping for every arm at a "
                    "given step -> paired rows); violation_probe = inconsistent dev generator")
ALLOWED_PROBES = ("schema_probe", "violation_probe")
PROBE_MODE = {"schema_probe": "consistent", "violation_probe": "inconsistent"}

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
           "only, NOT semantic evidence about cross-episode consolidation, replay or schema."),
    MID: ("EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens, "
          "isolated snapshot, single seed 20261224; directional probe only, NOT "
          "pre-registered evidence."),
}

# ---- arms ----
PLAIN_REF = e3c.PLAIN_REF             # 2l-p0
DENSE_REF = e3c.DENSE_REF              # 2l-p1
REF_REPLAY = e3c.REF_REPLAY            # e3-engram-replay
REF_MATCHED = e3c.REF_MATCHED          # e3-engram-matched
REF_DETACH = e3c.REF_DETACH            # e3b-replay-detach
REF_FROZEN = e3c.REF_FROZEN            # e3b-replay-frozen-fast
REF_SIGNAL = e3c.REF_SIGNAL            # e3b-replay-signal
REF_BOUNDARY = e3c.PRIMARY             # e3c-capture-slow
REF_NOVELTY = "e3c-capture-learned"
REF_CAPTURE_OFF = "e3c-capture-off"
E3_REFS = tuple(e3c.E3_REFS)
E3B_REFS = tuple(e3c.E3B_REFS)
E3C_REFS = (REF_BOUNDARY, REF_NOVELTY, REF_CAPTURE_OFF)
NEW_ARMS = ("e5-cross-consistent", "e5-replay-uniform", "e5-replay-off", "e5-cross-inconsistent")
ARMS = E3_REFS + E3B_REFS + E3C_REFS + NEW_ARMS
PRIMARY = "e5-cross-consistent"
SCHEMA_CONTROL = "e5-cross-inconsistent"
UNIFORM_ARM = "e5-replay-uniform"
REPLAY_OFF_ARM = "e5-replay-off"
SECONDARY_ARMS = (UNIFORM_ARM,)
CONTROL_ARMS = (REPLAY_OFF_ARM, SCHEMA_CONTROL)
FAST_ARMS = ARMS
MID_ARMS = ARMS
ENGRAM_ARMS = (REF_REPLAY, REF_MATCHED) + E3C_REFS + NEW_ARMS
PLUGS = ("fast_off", "slow_off", "gateoff", "slow_only_matched", "prior_only", "capture_off")

ARM_ENGRAM = {
    "e5-cross-consistent": {"variant": "e5_cross", "policy": "consistency", "stream": "consistent"},
    "e5-replay-uniform": {"variant": "e5_cross", "policy": "uniform", "stream": "consistent"},
    "e5-replay-off": {"variant": "e5_cross", "policy": "off", "stream": "consistent"},
    "e5-cross-inconsistent": {"variant": "e5_cross", "policy": "consistency",
                              "stream": "inconsistent"},
}

VARIANT_CARDS = {
    "e5_cross": {
        "arm": "E5 arms (see ARM_ENGRAM policy/stream)",
        "role": "persistent slow store + cross-episode stream + sleep replay/homeostasis",
        "capture_event": (f"write-phase -> read-phase episode boundary (end of chunk 0; the 8 "
                          f"engram writes at pos 2..16 are in-window; S_t = 1, identical E3c "
                          f"cascade)"),
        "slow_store": (f"persistent rank-16 store S across episodes: S <- EP_DECAY * S + "
                       f"eta_capture * tau_now (EP_DECAY = exp(-512/4096) = {EP_DECAY:.6f}) in "
                       f"sequential stream order within the 8-episode batch; NOT reset per "
                       f"episode"),
        "sleep": (f"every block of {BLOCK_EPISODES} episodes: homeostatic downscaling S <- "
                  f"{SLEEP_DECAY} * S (policies with downscale) then prioritised replay of R = "
                  f"{R_REPLAY} entries from a FIFO buffer (capacity {BUF_CAP}) by deterministic "
                  f"Gumbel-top-k weighted sampling; S <- S + REPLAY_ETA * sum_i outer(f_i, v_i) "
                  f"with REPLAY_ETA = 1/{R_REPLAY}"),
        "replay_policy": "see ARM_ENGRAM[arm].policy; within-simulator sweep maintains all 10 policies",
        "stop_gradient": ["q (query key code) in slow readout feature",
                          "gate (content gate) in slow readout amplitude",
                          "w_out.weight in slow readout decode",
                          "k_all/v_all in the tag/capture trace (bank keys/vals/occ/util untouched)",
                          "slow store / replay buffer updates (all detached, no autograd)"],
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())"),
        "slow_term_gradient_reaches": [],
        "slow_term_gradient_zero": ["ALL parameters (w_k, ln_k, ln_v, w_v, cleanup, gate_mlp, "
                                    "w_out, slow_scale, tok_emb/backbone, bank keys/values, "
                                    "W1 buffer, slow store, replay buffers)"],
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
E3C_EXPECTED_SHA256 = dict(e3d.E3C_EXPECTED_SHA256)
E3D_EXPECTED_SHA256 = {
    "plastic_8k_2l_e3d.py": "1c393d9188b4820e7a8ebbacb61275d096af8788a01375767dcfa1842ac052ee",
    "configs/plastic_8k_2l_e3d.json": "4a46499e41816ac749994d08da4f801d6e28ea32e5168dfd214a502113e0c4ba",
    "plastic_8k_2l_e3d_protocol.md": "cfe42fa83408779ff26bd83bb0fef3e19c403709ea076c4c276480428d7c523b",
}

# pre-registered reference eval hashes (read-only)
E3_REF_EVAL_SHA256 = dict(e3c.E3_REF_EVAL_SHA256)
E3B_REF_EVAL_SHA256 = dict(e3c.E3B_REF_EVAL_SHA256)
E3C_REF_EVAL_SHA256 = dict(e3d.E3C_REF_EVAL_SHA256)
E3_REF_EXPECTED_ACC = dict(e3c.E3_REF_EXPECTED_ACC)
E3B_REF_EXPECTED_ACC = dict(e3c.E3B_REF_EXPECTED_ACC)
E3C_REF_EXPECTED_ACC = dict(e3d.E3C_REF_EXPECTED_ACC)

E3C_MID_ARCHIVE = e3d.E3C_MID_ARCHIVE

FAST_GRAD_NONZERO_ENGRAM = e3b.FAST_GRAD_NONZERO_ENGRAM
SLOW_GRAD_EXPECTED_ENGRAM = []


def schema_spec() -> dict:
    return {
        "schema_block_tag": SCHEMA_BLOCK_TAG,
        "schema_rule": ("block-scoped schema: all 8 episodes of training block b (block = 8 "
                        "consecutive episodes = one training step) share the bijection "
                        "block_mapping(b) = default_rng([TRAIN_SEED, 777, b]).permutation(8) "
                        "(key-symbol index -> value-symbol index); fresh per block (8! = 40,320 "
                        "bijections; ~3 birthday collisions per 512 blocks); every episode "
                        "contains all 8 keys exactly once (keys permuted per episode) and every "
                        "value symbol exactly once"),
        "example_block_maps": [block_mapping(b, "train").tolist() for b in range(4)],
        "inconsistent_rule": ("fresh uniform random bijection per episode (rng permutation of the "
                              "8 value symbols); identical rng draw order as consistent so keys, "
                              "write order, query order, cue types and noise symbols are matched "
                              "per episode index"),
        "episode_layout": "identical E3/E3c 512-token associative recall (chunk 0 writes, chunk 1 cues, 241-token gap)",
        "probe_rule": PROBE_BLOCK_RULE,
        "matched_pair": True,
        "revision": ("protocol v2 (pre-registered before any v2 run): v1 fast pilot used one fixed "
                     "schema across the whole stream and the backbone memorized it (schema_probe "
                     "fast_only 100%, violation_probe true 12.5%); v2 scopes the schema to blocks"),
    }


def sleep_spec() -> dict:
    return {
        "block_episodes": BLOCK_EPISODES,
        "block_tokens": BLOCK_EPISODES * EP_LEN,
        "sleep_every_blocks": 1,
        "ep_decay": round(EP_DECAY, 10),
        "ep_decay_rule": f"exp(-{EP_LEN}/{CS_TAU_SLOW}) per episode capture (E3c tau_slow, continuous time)",
        "sleep_decay": SLEEP_DECAY,
        "replay_entries_per_sleep": R_REPLAY,
        "replay_eta": REPLAY_ETA,
        "buffer_capacity": BUF_CAP,
        "policies": list(POLICIES),
        "policy_downscale": {p: bool(POLICY_DOWNSCALE[p]) for p in POLICIES},
        "policy_replay": {p: bool(POLICY_REPLAY[p]) for p in POLICIES},
        "priority_formulas": {
            "uniform": "weights all 1",
            "consistency": (f"w_i = {PRIORITY_WEIGHT_FLOOR} + max(0, cos(f_i @ S, v_i)) with S "
                            f"the policy's post-downscale store (prior to replay)"),
            "surprise": f"w_i = {PRIORITY_WEIGHT_FLOOR} + write_novelty_i",
            "utility": (f"w_i = {PRIORITY_WEIGHT_FLOOR} + ||f_i||_2 / max_j ||f_j||_2 over buffer"),
            "recency": (f"w_i = {PRIORITY_WEIGHT_FLOOR} + (rank_i / max(1, n-1)) where rank_i is "
                        f"the serial rank in the buffer (oldest 0 .. newest 1)"),
            "oldnew": (f"two disjoint pools: R/2 uniform entries from blocks >= current-"
                       f"{RECENCY_BLOCKS_RECENT-1} (current + previous block), R/2 uniform entries "
                       f"from older blocks (block <= current-{RECENCY_BLOCKS_RECENT}); separate "
                       f"Gumbel streams"),
            "matched_deranged": (f"same selected entries as uniform; value codes cyclically "
                                 f"deranged among the selected set (equal budget, wrong content)"),
        },
        "selection_rule": ("deterministic Gumbel-top-k: score_i = log(w_i) + Gumbel(0,1) from "
                           "numpy default_rng([SEED, 700+policy_offset, step]); pick top min(R,n) "
                           "by descending score; ties broken by ascending serial"),
        "sleep_order": "commit episode captures -> homeostatic downscale -> priority scores -> replay add",
        "matched_deranged": "uniform selection with cyclically shifted value codes (equal budget)",
        "no_grad_into_fast": True,
    }


def capture_spec() -> dict:
    return {
        "cascade": "identical E3c E4 tag/capture cascade in the rank-16 slow basis (R=16, dv=64)",
        "tau_e": CS_TAU_E, "window": CS_WINDOW, "tau_slow": CS_TAU_SLOW,
        "ind_kappa": CS_IND_KAPPA, "ind_theta": CS_IND_THETA,
        "eta_e": CS_ETA_E, "eta_capture": CS_ETA_CAPTURE,
        "slow_read_amp": SLOW_READ_AMP,
        "boundary_pos": BOUNDARY_POS,
        "capture_signal": "S_t = 1 at the write->read boundary of every episode (all 8 writes in-window)",
        "tag_rule": ("write event: f = k @ W1 (rank-16); e <- e*exp(-dt/tau_e) + eta_e*(f outer v); "
                     "g_ind = e*sigmoid(kappa*(|e|-theta)); tau <- tau*exp(-dt/W) + g_ind"),
        "capture_transfer": (f"tau_now = tau * exp(-(boundary - t_t)/W); persistent store S <- "
                             f"{EP_DECAY:.6f} * S + eta_capture * tau_now per episode in sequential "
                             f"stream order within the batch; NOT reset per episode"),
        "slow_readout": ("r_slow = gate.detach() * normalize((q.detach() @ W1) @ w2) * 1.0; "
                         "out = F.linear(r_fast, W_out) + F.linear(r_slow, W_out.detach())"),
        "inner_replay_used": False,
        "note": ("E5 keeps E3c's isolated readout and E4 capture cascade and changes ONLY the slow "
                 "store lifespan (persistent), the episode stream (schema-consistent vs "
                 "inconsistent bijective mappings) and adds sleep replay/homeostasis at block "
                 "boundaries (plus a within-simulator 10-policy sweep)."),
    }


def taskbed_spec() -> dict:
    tb = dict(e3.taskbed_spec())
    tb["card_e5"] = CARD
    tb["card_e3c"] = PARENT_E3C_CARD
    tb["identical_to_e3_layout"] = True
    tb["identical_to_e3c_layout"] = True
    tb["identical_to_e3_stream"] = False
    tb["mapping_distribution"] = "bijective key->value permutation per episode (E3 used iid values with replacement)"
    tb["schema"] = schema_spec()
    tb["sleep"] = sleep_spec()
    return tb


def engram_spec(tiny: bool = False, arm: str = None) -> dict:
    out = dict(e3.engram_spec(tiny=tiny))
    out["slow_consolidation"] = "persistent capture-gated store + sleep replay/homeostasis (E5)"
    out["slow_readout_amp"] = SLOW_READ_AMP
    out["capture"] = {k: v for k, v in capture_spec().items() if k not in ("slow_readout",)}
    if arm is not None and arm in ARM_ENGRAM:
        out.update(ARM_ENGRAM[arm])
    return out


def replay_flops_per_token(policy: str) -> int:
    """Analytic per-token FLOPs of sleep (replay adds + consistency scoring), amortized over a block."""
    tok_block = float(BLOCK_EPISODES * EP_LEN)     # 4096
    replay_add = R_REPLAY * (2 * EN_SLOW_RANK * EN_DV)          # 32,768 / block
    select = 0.0
    if policy in ("consistency", "consistency_nodecay"):
        # score all buffered entries: (2*R*dv dot) + 3*dv cos ops; cap BUF_CAP entries
        select = BUF_CAP * (2 * EN_SLOW_RANK * EN_DV + 3 * EN_DV)
    return int(round((replay_add + select) / tok_block))


def efficiency_spec() -> dict:
    d, dk, dv, R = D_MODEL, EN_DK, EN_DV, EN_SLOW_RANK
    e3e = e3.efficiency_spec()
    en_params = int(e3e["engram_added_params"])
    dense_plastic_flops = int(e3e["dense_parent_plastic_flops_per_token"])
    base = e2.flops_per_token(PLAIN_REF)
    e3c_eff = e3c.efficiency_spec()
    e3c_extra = int(e3c_eff["engram_flops_per_token_amortized"])
    replay_by_arm = {arm: replay_flops_per_token(ARM_ENGRAM[arm]["policy"]) for arm in NEW_ARMS}
    added_by_arm = {arm: e3c_extra + replay_by_arm[arm] for arm in NEW_ARMS}
    total_by_arm = {arm: int(base["total"] + added_by_arm[arm]) for arm in NEW_ARMS}
    return {
        "engram_added_params": en_params,
        "engram_total_params": int(e3e["engram_total_params"]),
        "new_params_vs_e3": 0,
        "new_params_vs_e3c": 0,
        "new_params_vs_e3d": 0,
        "all_variants_same_params": True,
        "dense_parent_added_params": int(e3e["dense_parent_added_params"]),
        "e3c_engram_added_flops_per_token": e3c_extra,
        "replay_flops_per_token_by_arm": replay_by_arm,
        "engram_flops_per_token_amortized_by_arm": added_by_arm,
        "base_plain_flops_per_token": int(base["total"]),
        "engram_total_flops_per_token_by_arm": total_by_arm,
        "dense_parent_total_flops_per_token": int(e3e["dense_parent_total_flops_per_token"]),
        "dense_parent_plastic_flops_per_token": dense_plastic_flops,
        "engram_added_flops_ratio_vs_dense_plastic": {
            arm: round(added_by_arm[arm] / max(dense_plastic_flops, 1), 4) for arm in NEW_ARMS},
        "engram_fast_bank_state_floats_capacity": int(EN_SLOTS * (EN_KWTA + EN_DV)),
        "engram_fast_bank_state_floats_active_8slots": int(N_PAIRS * (EN_KWTA + EN_DV)),
        "engram_slow_store_floats": int(R * EN_DV),
        "engram_sweep_simulator_stores_floats": int(len(POLICIES) * R * EN_DV),
        "engram_replay_buffer_floats": int(BUF_CAP * (R + dv + N_META)),
        "engram_total_persistent_state_floats_arm": int(R * EN_DV + BUF_CAP * (R + dv + N_META)),
        "engram_fixed_basis_floats": int(EN_DK * R),
        "dense_parent_fast_state_floats": int(e3e["dense_parent_fast_state_floats"]),
        "note": ("analytic matmul counts (2 x MACs) amortized over the 512-token episode; E5 = "
                 "E3c engram FLOPs/token (32,000) + sleep replay adds (R=16 outers / 4,096 tok = "
                 "8 FLOPs/token) + consistency-policy scoring over the 256-entry buffer (140 "
                 "FLOPs/token for the consistency policy only); the 9 non-active sweep simulator "
                 "stores are diagnostics (10,240 floats) and are not needed by a single arm; "
                 "Python loop / sampling overhead is not in FLOPs (measured wall-clock reported)."),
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
    b["sleep_blocks"] = int(b["steps"])
    b["curve_steps"] = list(CURVE_STEPS[budget])
    b["early_step"] = int(EARLY_STEP[budget])
    return b


def comparisons_for(arm: str):
    """Schema family S (Holm m=2) for PRIMARY vs schema control."""
    return (
        (arm, SCHEMA_CONTROL, "slow_only_prior", "schema_probe",
         f"S1 schema transfer: slow_only_prior on schema_probe vs no-schema control "
         f"{SCHEMA_CONTROL} (>=25% floor)"),
        (arm, SCHEMA_CONTROL, "slow_only_prior_early", "schema_probe",
         f"S2 assimilation speed: slow_only_prior on schema_probe at early checkpoint step "
         f"(fast {EARLY_STEP['fast']} / mid {EARLY_STEP['mid']}) vs {SCHEMA_CONTROL} (>=25% floor)"),
    )


PRIMARY_COMPARISONS = comparisons_for(PRIMARY)
RETENTION_COMPARISONS = (
    (PRIMARY, REPLAY_OFF_ARM, "shortlag_retention",
     f"R1 sleep replay short-lag old-episode retention vs {REPLAY_OFF_ARM} (>=25% floor)"),
    (PRIMARY, REPLAY_OFF_ARM, "slow_only_prior",
     f"R2 sleep non-harm: schema_probe slow_only_prior non-inferior to {REPLAY_OFF_ARM} "
     f"(margin {NI_MARGIN_PP:+.1f} pp)"),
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
    if arm in NEW_ARMS:
        return "new"
    return "unknown"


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
    return (ROOT / f"plastic_8k_2l_e5_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e5_results_{budget}.md")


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


def lr_at_step(s: int, steps: int, warmup: int) -> float:
    return e3.lr_at_step(s, steps, warmup)


# =========================================================== E5 taskbed / episodes
def _rng(split: str, idx: int, tag: int = None):
    if split not in SPLIT_TAGS:
        raise ValueError(split)
    seed = TRAIN_SEED if split == "train" else DEV_SEED
    tagv = SPLIT_TAGS[split] if tag is None else int(tag)
    return np.random.default_rng([int(seed), int(tagv), int(idx)])


def make_episode(split: str, idx: int, mode: str, cue_mode: str = "train_mix",
                 probe_tag: int = None, mapping_override=None) -> dict:
    """Deterministic E5 512-token associative recall episode with a bijective key->value mapping.

    mode == "consistent":   block-scoped schema: mapping = block_mapping(idx // 8, split)
    mode == "inconsistent": fresh uniform random bijection per episode
    The RNG draw order is identical in both modes (the permutation is drawn in both and only
    overridden in consistent mode), so keys / query order / cue types / noise symbols are matched
    per (split, idx) across modes. mapping_override forces a given bijection (probe episodes for
    a target training block). If probe_tag is given (retention probes), query order and cue-mode
    RNG come from [DEV_SEED, probe_tag, idx]; writes keep the training mapping.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    rng = _rng(split, idx)
    keys = rng.permutation(N_KEY_SYMBOLS).astype(np.int64)[:N_PAIRS]
    perm_draw = rng.permutation(N_VAL_SYMBOLS).astype(np.int64)
    if mapping_override is not None:
        mapping = np.asarray(mapping_override, dtype=np.int64)
    elif mode == "consistent":
        mapping = block_mapping(idx // BLOCK_EPISODES, split)
    else:
        mapping = perm_draw
    if probe_tag is None:
        q_rng = rng
    else:
        q_rng = _rng(split, idx, tag=probe_tag)
        # consume the same draws as the episode stream so consistent/inconsistent stay matched
        q_rng.permutation(N_KEY_SYMBOLS)
        q_rng.permutation(N_VAL_SYMBOLS)
    query_pairs = q_rng.permutation(N_PAIRS).astype(np.int64)
    if cue_mode == "train_mix":
        cue_types = q_rng.choice(3, size=Q_PER_EP, p=e3.CUE_TRAIN_PROBS).astype(np.int64)
    elif cue_mode == "true":
        cue_types = np.zeros(Q_PER_EP, dtype=np.int64)
    elif cue_mode == "noisy_key":
        cue_types = np.ones(Q_PER_EP, dtype=np.int64)
    elif cue_mode == "mask_key":
        cue_types = np.full(Q_PER_EP, 2, dtype=np.int64)
    else:
        raise ValueError(f"unknown cue_mode {cue_mode}")
    noise_sym = q_rng.integers(0, N_KEY_SYMBOLS - 1, size=Q_PER_EP).astype(np.int64)

    values = mapping[keys]          # value-symbol index for write slot i (key = keys[i])
    x = np.full(EP_LEN, e3.FILL_ID, dtype=np.int64)
    x[e3.WRITE_MARK_POS] = e3.WRITE_MARK_ID
    key_ids = np.asarray(KEY_IDS, dtype=np.int64)
    val_ids = np.asarray(VALUE_IDS, dtype=np.int64)
    for i in range(N_PAIRS):
        base = WRITE_START + i * 2
        x[base] = key_ids[keys[i]]
        x[base + 1] = val_ids[values[i]]
    gold = []
    for j in range(Q_PER_EP):
        p = int(query_pairs[j])
        q0 = e3.CUE_START + j * Q_LEN
        ck = int(key_ids[keys[p]])
        ct = int(cue_types[j])
        if ct == 1:
            alt = int(noise_sym[j])
            if alt >= int(keys[p]):
                alt += 1
            ck = int(key_ids[alt])
        elif ct == 2:
            ck = e3.MASK_PARTIAL_ID
        x[q0] = e3.CUE_MARK_ID
        x[q0 + 1] = ck
        x[q0 + 2] = e3.SENT_ID
        gold.append(int(val_ids[int(values[p])]))
    assert len(gold) == len(LOSS_LOCAL)
    ep = {"x": x, "gold": np.asarray(gold, dtype=np.int64), "keys": keys, "values": values,
          "mapping": mapping, "query_pairs": query_pairs, "cue_types": cue_types,
          "noise_sym": noise_sym, "cue_mode": cue_mode, "mode": mode, "split": split,
          "idx": int(idx), "book": f"{int(idx):04d}"}
    return ep


def make_shuffled_memory_episode(ep: dict) -> dict:
    written = np.roll(ep["values"], -1)
    x = ep["x"].copy()
    for i in range(N_PAIRS):
        base = WRITE_START + i * 2
        x[base + 1] = VALUE_IDS[int(written[i])]
    out = dict(ep)
    out["x"] = x
    out["values_written"] = written
    out["derangement"] = "stored_value[i] = original_value[(i+1) mod 8]"
    return out


def make_random_write_episode(ep: dict, seed_tag: int = 991) -> dict:
    rng = np.random.default_rng([int(DEV_SEED), int(seed_tag), int(ep["idx"])])
    written = rng.integers(0, N_VAL_SYMBOLS, size=N_PAIRS).astype(np.int64)
    x = ep["x"].copy()
    for i in range(N_PAIRS):
        base = WRITE_START + i * 2
        x[base + 1] = VALUE_IDS[int(written[i])]
    out = dict(ep)
    out["x"] = x
    out["values_written"] = written
    out["derangement"] = "written values re-drawn uniformly at random"
    return out


def make_no_write_episode(ep: dict) -> dict:
    x = ep["x"].copy()
    x[e3.WRITE_MARK_POS + 1:WRITE_END + 1] = e3.FILL_ID
    x[e3.WRITE_MARK_POS] = e3.FILL_ID
    out = dict(ep)
    out["x"] = x
    out["derangement"] = "chunk-0 write phase removed (no engram writes)"
    return out


def probe_episodes(probe: str, cond: str, n: int = None, block: int = 0):
    """Fixed dev probe episodes for an E5 probe family.

    schema_probe: dev episodes (dev rng keys/query/cue noise) under the bijection of the target
    training block `block` (block_mapping(block, 'train')) -> same mapping & gold for every arm.
    violation_probe: inconsistent dev generator (fresh bijection per dev episode, no schema).
    """
    if probe not in ALLOWED_PROBES:
        raise ValueError(probe)
    n = int(DEV_EPISODES if n is None else n)
    if probe == "schema_probe":
        bm = block_mapping(int(block), "train")
        if cond in CUE_MODES:
            return [make_episode("dev", i, "consistent", cond, mapping_override=bm)
                    for i in range(n)]
        base = lambda i: make_episode("dev", i, "consistent", "true", mapping_override=bm)
        if cond == "shuffled_memory":
            return [make_shuffled_memory_episode(base(i)) for i in range(n)]
        if cond == "random_write":
            return [make_random_write_episode(base(i)) for i in range(n)]
        if cond == "no_write":
            return [make_no_write_episode(base(i)) for i in range(n)]
        raise ValueError(f"unknown probe condition {cond}")
    mode = "inconsistent"
    if cond in CUE_MODES:
        return [make_episode("dev", i, mode, cond) for i in range(n)]
    if cond == "shuffled_memory":
        return [make_shuffled_memory_episode(make_episode("dev", i, mode, "true"))
                for i in range(n)]
    if cond == "random_write":
        return [make_random_write_episode(make_episode("dev", i, mode, "true"))
                for i in range(n)]
    if cond == "no_write":
        return [make_no_write_episode(make_episode("dev", i, mode, "true")) for i in range(n)]
    raise ValueError(f"unknown probe condition {cond}")


def retention_probe_episodes(block: int, mode: str):
    """8 probe episodes (64 rows) built from the exact training maps of `block` (episodes
    block*8 .. block*8+7), fresh dev-derived query order, cue mode true."""
    eps = []
    probe_tag = 301 + int(block)
    for slot in range(BLOCK_EPISODES):
        idx = int(block) * BLOCK_EPISODES + slot
        base = make_episode("train", idx, mode, "train_mix")
        pr = make_episode("train", idx, mode, "true", probe_tag=probe_tag)
        pr["book"] = f"b{int(block):04d}e{slot:02d}"
        pr["retention_block"] = int(block)
        pr["train_idx"] = idx
        assert np.array_equal(pr["mapping"], base["mapping"])
        eps.append(pr)
    return eps


def build_train_batch_e5(step: int, mode: str):
    eps = [make_episode("train", step * EPISODES_PER_STEP + slot, mode, "train_mix")
           for slot in range(EPISODES_PER_STEP)]
    x = np.stack([e["x"] for e in eps])
    gold = np.stack([e["gold"] for e in eps])
    return x, gold, eps


def stream_mode(arm: str) -> str:
    return ARM_ENGRAM[arm]["stream"]


# =============================================================== E5 engram layer
class EngramLayerE5(e3.EngramLayer):
    """E3 EngramLayer + persistent slow store across episodes + sleep replay/homeostasis.

    0 new parameters (parameter set exactly E3's); new non-parameter buffers: persistent slow
    store S (R x dv), 10 sweep simulator stores (P x R x dv) and the FIFO replay buffer
    (BUF_CAP x (R + dv + N_META)). `_replay` is inherited but NEVER called.
    """

    def __init__(self, d, tok_emb, variant="e5_cross", active_policy="consistency",
                 stream="consistent", **kwargs):
        if variant != "e5_cross":
            raise ValueError(f"unknown E5 variant {variant}")
        if active_policy not in POLICIES:
            raise ValueError(f"unknown policy {active_policy}")
        e3.EngramLayer.__init__(self, d, tok_emb, **kwargs)
        self.variant = str(variant)
        self.active_policy = str(active_policy)
        self.active_index = int(POLICY_INDEX[self.active_policy])
        self.stream_mode = str(stream)
        self.register_buffer("sim_stores", torch.zeros(len(POLICIES), self.slow_rank, self.dv))
        self.register_buffer("replay_f", torch.zeros(BUF_CAP, self.slow_rank))
        self.register_buffer("replay_v", torch.zeros(BUF_CAP, self.dv))
        self.register_buffer("replay_meta", torch.zeros(BUF_CAP, N_META))
        self.register_buffer("replay_count", torch.zeros(1, dtype=torch.long))
        self.register_buffer("replay_ptr", torch.zeros(1, dtype=torch.long))
        self._prior_cache = None
        self._last_step = 0

    # ---- isolated, fully stop-gradient slow readout (identical to E3c) ----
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
        return e3c.EngramLayerE3c._dense_write_pair_cos(self, prev, wk_pos)

    # ---- replay-buffer record (training only; detached) ----
    def _record_entries(self, F_w, V_w, nov, util, ksym, vsym, pos_list, wm, step, dev):
        """Append write entries to the FIFO ring buffer (B x n_w flattened)."""
        n_w = len(pos_list)
        sel = wm.reshape(-1).nonzero().squeeze(1)
        n_new = int(sel.numel())
        if n_new == 0:
            return
        R_, dv_ = self.slow_rank, self.dv
        Ff = F_w.reshape(-1, R_)[sel]
        Vf = V_w.reshape(-1, dv_)[sel]
        novf = nov.reshape(-1)[sel]
        utilf = util.reshape(-1)[sel]
        ksf = ksym.reshape(-1)[sel]
        vsf = vsym.reshape(-1)[sel]
        posf = pos_list_tensor(pos_list, n_w, wm, dev).reshape(-1)[sel]
        ptr = int(self.replay_ptr.item())
        idx = (ptr + torch.arange(n_new, device=dev)) % BUF_CAP
        serial = float(step) * float(N_PAIRS * wm.shape[0]) + torch.arange(n_new, device=dev).float()
        meta = torch.stack([
            novf, utilf, serial,
            torch.full((n_new,), float(step), device=dev), ksf, vsf, posf], dim=1)
        self.replay_f.index_copy_(0, idx, Ff.detach().float())
        self.replay_v.index_copy_(0, idx, Vf.detach().float())
        self.replay_meta.index_copy_(0, idx, meta.detach().float())
        self.replay_ptr.fill_(int((ptr + n_new) % BUF_CAP))
        self.replay_count.fill_(int(min(int(self.replay_count.item()) + n_new, BUF_CAP)))

    # ---- sleep: homeostatic downscale + prioritised replay for every policy simulator ----
    def sleep_step(self, step: int) -> dict:
        if not self.training:
            return {}
        n = int(self.replay_count.item())
        out = {"sleep_step": int(step), "buffer_n": n}
        with torch.no_grad():
            dev = self.sim_stores.device
            if n == 0:
                return out
            Fb = self.replay_f[:n].detach().cpu().float()
            Vb = self.replay_v[:n].detach().cpu().float()
            Mb = self.replay_meta[:n].detach().cpu().float()
            serial = Mb[:, 2].numpy().astype(np.float64)
            order = np.argsort(serial, kind="stable")
            Fb, Vb, Mb = Fb[order], Vb[order], Mb[order]
            nov = Mb[:, 0]
            util = Mb[:, 1]
            serial_s = Mb[:, 2]
            blk = Mb[:, 3]
            serial_np = serial_s.numpy()
            blk_np = blk.numpy()
            rank_rec = np.linspace(0.0, 1.0, n, dtype=np.float64) if n > 1 else np.zeros(1)
            stores = self.sim_stores.detach().cpu().float().clone()
            realized = {}
            for p, name in enumerate(POLICIES):
                S = stores[p]
                if POLICY_DOWNSCALE[name]:
                    S = S * SLEEP_DECAY
                if not POLICY_REPLAY[name]:
                    stores[p] = S
                    realized[name] = 0
                    continue
                m = min(R_REPLAY, n)
                seed = [SEED, SLEEP_SEED_BASE + int(POLICY_SEED_OFFSET[name]), int(step)]
                rng = np.random.default_rng(seed)
                if name in ("consistency", "consistency_nodecay"):
                    pred = torch.einsum("ir,rv->iv", Fb, S)
                    cos = (pred * Vb).sum(-1) / (pred.norm(dim=-1) * Vb.norm(dim=-1) + 1e-8)
                    w = PRIORITY_WEIGHT_FLOOR + cos.clamp(min=0.0).numpy().astype(np.float64)
                elif name == "surprise":
                    w = PRIORITY_WEIGHT_FLOOR + nov.numpy().astype(np.float64)
                elif name == "utility":
                    u = util.numpy().astype(np.float64)
                    um = max(float(u.max()), 1e-8)
                    w = PRIORITY_WEIGHT_FLOOR + u / um
                elif name == "recency":
                    w = PRIORITY_WEIGHT_FLOOR + rank_rec
                elif name in ("uniform", "uniform_nodecay", "matched_deranged"):
                    w = np.ones(n, dtype=np.float64)
                elif name == "oldnew":
                    recent = blk_np >= (float(step) - (RECENCY_BLOCKS_RECENT - 1) - 1e-6)
                    old = blk_np <= (float(step) - RECENCY_BLOCKS_RECENT - 1e-6)
                    picks = []
                    for mask, sd in ((recent, seed), (old, [seed[0], seed[1] + 50, seed[2]])):
                        idxs = np.where(mask)[0]
                        if len(idxs) == 0:
                            continue
                        k = min(R_REPLAY // 2, len(idxs))
                        r = np.random.default_rng(sd)
                        g = r.gumbel(size=len(idxs))
                        sel = idxs[np.argsort(-g, kind="stable")[:k]]
                        picks.extend(sel.tolist())
                    pick = np.asarray(picks, dtype=np.int64)
                    w = None
                else:
                    w = np.ones(n, dtype=np.float64)
                if name != "oldnew":
                    g = rng.gumbel(size=n)
                    score = np.log(np.maximum(w, 1e-12)) + g
                    pick = np.argsort(-score, kind="stable")[:m]
                Vsel = Vb[pick]
                if name == "matched_deranged" and len(pick) > 1:
                    Vsel = torch.roll(Vsel, shifts=-1, dims=0)
                Fsel = Fb[pick]
                delta = REPLAY_ETA * torch.einsum("ir,iv->rv", Fsel, Vsel).float()
                S = S + delta
                stores[p] = S
                realized[name] = int(len(pick))
            self.sim_stores.copy_(stores.to(dev))
            out["replay_realized"] = realized
            out["store_norms"] = {p: round(float(stores[pi].norm()), 5)
                                  for pi, p in enumerate(POLICIES)}
        return out

    def active_store(self):
        return self.sim_stores[self.active_index]

    def store_norms(self) -> dict:
        with torch.no_grad():
            return {p: round(float(self.sim_stores[i].norm()), 6) for i, p in enumerate(POLICIES)}

    def forward(self, x, ids, state=None, flags=None):
        B, T, d = x.shape
        dev = x.device
        flags = flags or {}
        xf = x.float()
        kid = self.key_ids_buf.to(dev)
        vid = self.value_ids_buf.to(dev)
        is_key = torch.isin(ids, kid)
        is_val = torch.isin(ids, vid)
        prev = torch.cat([torch.full((B, 1), -1, dtype=ids.dtype, device=dev), ids[:, :-1]],
                         dim=1)
        prev_is_key = torch.isin(prev, kid)
        write_mask = is_val & prev_is_key
        prior_only = bool(flags.get("prior_only"))
        capture_on = (flags.get("capture") != "off") and not prior_only
        eval_frozen = (not self.training) or bool(flags.get("freeze_store")) or prior_only
        step = int(flags.get("step", self._last_step))
        self._last_step = step
        is_chunk0 = state is None
        if is_chunk0:
            keys = torch.zeros(B, self.n_slots, self.dk, device=dev, dtype=torch.float32)
            vals = torch.zeros(B, self.n_slots, self.dv, device=dev, dtype=torch.float32)
            occ = torch.zeros(B, self.n_slots, device=dev, dtype=torch.float32)
            util = torch.zeros(B, self.n_slots, device=dev, dtype=torch.float32)
            e_tr = torch.zeros(B, self.slow_rank, self.dv, device=dev, dtype=torch.float32)
            tau_tr = torch.zeros(B, self.slow_rank, self.dv, device=dev, dtype=torch.float32)
            t_e = torch.zeros(B, device=dev, dtype=torch.float32)
            t_t = torch.zeros(B, device=dev, dtype=torch.float32)
            t_off = 0
            pending = torch.zeros(B, device=dev, dtype=torch.bool)
            n_captures = 0
            w2_ep = None
            tau_now = None
        else:
            keys, vals = state["keys"], state["vals"]
            occ, util = state["occ"], state["util"]
            e_tr, tau_tr = state["e"], state["tau"]
            t_e, t_t = state["t_e"], state["t_t"]
            t_off = int(state["t_off"])
            pending = state["pending"]
            n_captures = int(state.get("n_captures", 0))
            w2_ep = state["w2"]
            tau_now = state.get("tau_now")
        st_acc = {}

        def _acc(name, v):
            if torch.is_tensor(v):
                st_acc.setdefault(name, []).append(float(v.detach().mean()))
            else:
                st_acc.setdefault(name, []).append(float(v))

        # prior store snapshot (before any capture of this episode/batch) for chunk-0 readout
        store_prior = self.sim_stores[self.active_index].detach().float().clone()  # (R,dv)
        if flags.get("capture") == "off":
            store_prior = torch.zeros_like(store_prior)
        w2_prior = store_prior.unsqueeze(0).expand(B, -1, -1).contiguous()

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

        # ---- sparse novel allocation / overwrite (write chunk; identical to E3c) ----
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
            F_l, V_l, nov_l, util_l, ks_l, vs_l, wm_l = [], [], [], [], [], [], []
            for t in pos_list:
                m = write_mask[:, t]
                if not bool(m.any()):
                    continue
                qk = k_all[:, t].detach()
                vv = v_all[:, t].detach()
                feat_w = torch.einsum("bd,dr->br", qk, self.slow_w1.detach()).detach()
                outer = torch.einsum("br,bv->brv", feat_w, vv)
                tg = torch.full((B,), float(t_off + t), device=dev, dtype=torch.float32)
                dt_e = (tg - t_e).clamp(min=0.0)
                dec_e = torch.where(m, torch.exp(-dt_e / CS_TAU_E), torch.ones_like(t_e))
                e_tr = e_tr * dec_e.view(B, 1, 1)
                e_tr = torch.where(m.view(B, 1, 1), e_tr + CS_ETA_E * outer, e_tr)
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
                if is_chunk0:
                    F_l.append(feat_w.detach())
                    V_l.append(vv.detach())
                    nov_l.append(nov_by_pos[t].detach())
                    util_l.append(feat_w.norm(dim=-1).detach())
                    ks_l.append((prev[:, t] - KEY_IDS[0]).float().detach())
                    vs_l.append((ids[:, t] - VALUE_IDS[0]).float().detach())
                    wm_l.append(m.detach())
            if is_chunk0 and len(F_l) > 0:
                F_w = torch.stack(F_l, dim=1)       # (B,n_w,R)
                V_w = torch.stack(V_l, dim=1)       # (B,n_w,dv)
                nov_w = torch.stack(nov_l, dim=1)
                util_w = torch.stack(util_l, dim=1)
                ks_w = torch.stack(ks_l, dim=1)
                vs_w = torch.stack(vs_l, dim=1)
                wm_b = torch.stack(wm_l, dim=1)     # (B,n_w)
                pos_list_w = pos_list[:wm_b.shape[1]]

        # ---- end-of-chunk-0 boundary capture: persistent store update (sequential batch order) ----
        if is_chunk0:
            t_b = float(t_off + CTX)
            dt_t = (t_b - t_t).clamp(min=0.0)
            tau_b = tau_tr * torch.exp(-dt_t / CS_WINDOW).view(B, 1, 1)
            tau_now = torch.where(pending.view(B, 1, 1), tau_b, torch.zeros_like(tau_b))
            if prior_only:
                w2_ep = w2_prior.clone()
                tau_now = torch.zeros_like(tau_now)
            elif not capture_on:
                w2_ep = torch.zeros(B, self.slow_rank, self.dv, device=dev, dtype=torch.float32)
                tau_now = torch.zeros_like(tau_now)
            elif eval_frozen:
                with torch.no_grad():
                    local = store_prior.clone()
                    w2_list = []
                    for b in range(B):
                        local = EP_DECAY * local + CS_ETA_CAPTURE * tau_now[b]
                        w2_list.append(local.clone())
                    w2_ep = torch.stack(w2_list, dim=0)
            else:
                with torch.no_grad():
                    stores = self.sim_stores.detach().clone()       # (P,R,dv)
                    w2_list = []
                    for b in range(B):
                        stores = EP_DECAY * stores + CS_ETA_CAPTURE * tau_now[b].unsqueeze(0)
                        w2_list.append(stores[self.active_index].clone())
                    self.sim_stores.copy_(stores)
                    w2_ep = torch.stack(w2_list, dim=0)
                    if w_idx.numel() and len(F_l) > 0:
                        self._record_entries(F_w, V_w, nov_w, util_w, ks_w, vs_w,
                                             pos_list_w, wm_b, step, dev)
            n_captures = int(pending.sum().item())
            _acc("cap_tag_norm", tau_now[pending].flatten(1).norm(dim=1))
            _acc("cap_w2_norm", w2_ep[pending].flatten(1).norm(dim=1))
            _acc("tau_now_norm", tau_now.flatten(1).norm(dim=1))
            tau_tr = torch.where(pending.view(B, 1, 1), torch.zeros_like(tau_tr), tau_tr)

        # ---- bank + separation diagnostics ----
        if w_idx.numel() and is_chunk0:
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
        _acc("slow_store_norm", store_prior.norm())
        _acc("slow_scale", self.slow_scale.detach())

        # ---- fast read (K-step cleanup + content gate) + isolated slow read ----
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
            w2_rows = (w2_prior if is_chunk0 else w2_ep)
            r_slow, r_slow_raw = self.slow_readout(q, gate, w2_rows[b_idx], r_ref=r, flags=flags)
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
            if flags and flags.get("prior_collect") and not is_chunk0:
                # cache q / gate / positions for fast store scoring; filter later to LOSS_LOCAL
                self._prior_cache = {
                    "q": q.detach().cpu(), "gate": gate.detach().cpu(),
                    "b_idx": b_idx.detach().cpu(), "t_idx": t_idx.detach().cpu(),
                    "tau_now": None if tau_now is None else tau_now.detach().cpu(),
                }
        x_out = xf + out
        stats = {k_: float(np.mean(v_)) for k_, v_ in st_acc.items()}
        stats.update({"n_writes": n_writes, "n_alloc": n_alloc, "n_overwrite": n_overwrite,
                      "n_captures": n_captures, "replay_buffer_n": int(self.replay_count.item())})
        new_state = {"keys": keys, "vals": vals, "occ": occ, "util": util, "w2": w2_ep,
                     "tau_now": tau_now, "e": e_tr, "tau": tau_tr, "t_e": t_e, "t_t": t_t,
                     "t_off": t_off + T, "pending": pending, "n_captures": n_captures,
                     "n_writes": n_writes}
        return x_out, new_state, stats


def pos_list_tensor(pos_list, n_w, wm, dev):
    """(B, n_w) tensor of global write positions (constant across batch)."""
    vals = torch.tensor([float(p) for p in pos_list], device=dev, dtype=torch.float32)
    return vals.unsqueeze(0).expand(wm.shape[0], -1).contiguous()


class EngramTwoLLME5(e3.EngramTwoLLM):
    """2L/8k plain CortexLM skeleton + EngramLayerE5 side-path before ln_f."""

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
            self.engram = EngramLayerE5(
                d=int(full["d_model"]), tok_emb=self.tok_emb,
                variant=str(en.get("variant", "e5_cross")),
                active_policy=str(en.get("policy", "consistency")),
                stream=str(en.get("stream", "consistent")),
                dk=int(en["dk"]), kwta=int(en["kwta"]), dv=int(en["dv"]),
                n_slots=int(en["n_slots"]), topk_read=int(en["topk_read"]),
                temp=float(en["temp"]), cleanup_k=int(en["cleanup_k"]),
                gate_hidden=int(en["gate_hidden"]), slow_rank=int(en["slow_rank"]),
                replay_steps=int(en["replay_steps"]), replay_lr=float(en["replay_lr"]),
                slow_w1_std=float(en["slow_w1_std"]), tau_alloc=float(en["tau_alloc"]),
                tau_overwrite=float(en["tau_overwrite"]), replay_mode=str(en["replay_mode"]),
                slow_scale_init=float(en["slow_scale_init"]),
                o_init_std=0.02 / math.sqrt(2 * int(full["n_layers"])))

    def sleep_step(self, step: int) -> dict:
        if self.engram is not None:
            return self.engram.sleep_step(step)
        return {}


# ================================================================== model build
def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in NEW_ARMS:
        raise ValueError(f"{arm} is a read-only reference; E5 builds only {NEW_ARMS}")
    cfg = m2.cfg_for_arm(PLAIN_REF, tiny=tiny, seed=seed)
    cfg["arm"] = arm
    cfg["card_e5"] = CARD
    ens = engram_spec(tiny=tiny)
    ens.update(ARM_ENGRAM[arm])
    ens["replay_mode"] = "engram"
    cfg["engram"] = ens
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = EngramTwoLLME5(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    if cfg.get("engram"):
        if str(cfg["engram"].get("variant", "")) == "e5_cross":
            model = EngramTwoLLME5(cfg)
        else:
            model = e3c.build_model_from_cfg(cfg, device=device)
            return model
    else:
        model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


def arm_layout(arm: str) -> dict:
    if ref_kind(arm) in ("e3", "e3b", "e3c"):
        return e3c.arm_layout(arm)
    return {"d_model": D_MODEL, "n_layers": N_LAYERS, "n_heads": m2.N_HEADS, "vocab": VOCAB,
            "d_ff": int(m2.ARM_SPECS[PLAIN_REF]["d_ff"]), "n_attn": N_LAYERS,
            "n_plastic": 0, "kind": "engram", "plastic_heads": 0, "dk": EN_DK, "dv": EN_DV,
            "layout": "engram", "replace_blocks": []}


def analytic_param_breakdown(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown E5 arm {arm}")
    if ref_kind(arm) in ("e3", "e3b", "e3c"):
        return e3c.analytic_param_breakdown(arm)
    b = dict(e3.analytic_param_breakdown(REF_REPLAY))
    b["layout"] = "engram"
    b["variant"] = ARM_ENGRAM[arm]["variant"]
    b["policy"] = ARM_ENGRAM[arm]["policy"]
    b["stream"] = ARM_ENGRAM[arm]["stream"]
    return b


def flops_per_token(arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError(f"unknown E5 arm {arm}")
    if ref_kind(arm) in ("e3", "e3b", "e3c"):
        return e3c.flops_per_token(arm)
    eff = efficiency_spec()
    base = e2.flops_per_token(PLAIN_REF)
    extra = int(eff["engram_flops_per_token_amortized_by_arm"][arm])
    out = dict(base)
    out["total"] = int(base["total"] + extra)
    out["engram"] = extra
    out["replay"] = int(eff["replay_flops_per_token_by_arm"][arm])
    out["variant"] = ARM_ENGRAM[arm]["variant"]
    return out


# ====================================================================== trainer
def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


def e5_step_loss(model, x_np, gold_np, device, step=None, flags=None):
    """One optimisation step on an E5 batch: mean CE over the 64 supervised answer tokens."""
    fl = dict(flags or {})
    if step is not None:
        fl["step"] = int(step)
    xb = torch.from_numpy(np.asarray(x_np, dtype=np.int64)).to(device)
    gb = torch.from_numpy(np.asarray(gold_np, dtype=np.int64)).to(device)
    loc = torch.tensor(LOSS_LOCAL, dtype=torch.long, device=device)
    state = None
    st_acc = {}
    sel = None
    for c in range(EP_CHUNKS):
        xc = xb[:, c * CTX:(c + 1) * CTX]
        logits_c, _h, state, lstats_c = model.forward_chunk(xc, state=state, flags=fl)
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


_EP_CACHE = {}


def _cached_probe_eps(probe: str, cond: str, n: int, block: int = 0):
    blk = int(block) if probe == "schema_probe" else 0
    key = (probe, cond, int(n), blk)
    if key not in _EP_CACHE:
        _EP_CACHE[key] = probe_episodes(probe, cond, n=int(n), block=blk)
    return _EP_CACHE[key]


def _cached_retention_eps(block: int, mode: str):
    key = ("ret", int(block), mode)
    if key not in _EP_CACHE:
        _EP_CACHE[key] = retention_probe_episodes(int(block), mode)
    return _EP_CACHE[key]


def _bits_from_correct(correct_list) -> str:
    return "".join("1" if int(v) > 0 else "0" for v in correct_list)


# ---------------------------------------------------------------- probe scoring
def collect_probe_cache(model, device, eps, batch=16, use_amp=True):
    """One shared forward (capture enabled, frozen stores) collecting q / gate / tau_now at the
    supervised query-key positions, for fast value-code-space store scoring."""
    n = len(eps)
    x_all = np.stack([e["x"] for e in eps]).astype(np.int64)
    gold_all = np.stack([e["gold"] for e in eps]).astype(np.int64)
    flags = {"fast": "off", "slow": "off", "freeze_store": True, "prior_collect": True}
    amp = bool(use_amp) and device.type == "cuda"
    model.eval()
    qs, gates, tau_list, ep_of_row, gold_sym = [], [], [], [], []
    loss_t = torch.tensor(LOSS_LOCAL, dtype=torch.long)
    loc_a = np.asarray(LOSS_LOCAL, dtype=np.int64)
    with torch.no_grad():
        for b0 in range(0, n, batch):
            b1 = min(b0 + batch, n)
            xb = torch.from_numpy(x_all[b0:b1]).to(device)
            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _l0, _h0, st0, _ = model.forward_chunk(xb[:, :CTX], state=None, flags=flags)
                    _l1, _h1, st1, _ = model.forward_chunk(xb[:, CTX:], state=st0, flags=flags)
            else:
                _l0, _h0, st0, _ = model.forward_chunk(xb[:, :CTX], state=None, flags=flags)
                _l1, _h1, st1, _ = model.forward_chunk(xb[:, CTX:], state=st0, flags=flags)
            cache = model.engram._prior_cache
            model.engram._prior_cache = None
            if cache is None:
                raise RuntimeError("prior cache missing")
            q = cache["q"]
            gate = cache["gate"]
            b_idx = cache["b_idx"].numpy()
            t_idx = cache["t_idx"].numpy()
            msk = np.isin(t_idx, loc_a)
            q = q[msk]
            gate = gate[msk]
            b_idx = b_idx[msk]
            t_idx = t_idx[msk]
            Bcur = b1 - b0
            nq = Bcur * Q_PER_EP
            if int(msk.sum()) != nq:
                raise RuntimeError(f"cache rows {int(msk.sum())} != {nq} (cue mode must be true)")
            order = np.lexsort((t_idx, b_idx))
            q = q[order]
            gate = gate[order]
            b_sort = b_idx[order]
            qs.append(q.float())
            gates.append(gate.float())
            tau_list.append(cache["tau_now"].float())
            ep_of_row.append(torch.from_numpy(b_sort.astype(np.int64) + int(b0)))
            gsym = torch.from_numpy((gold_all[b0:b1] - VALUE_IDS[0]).astype(np.int64)).reshape(-1)
            gold_sym.append(gsym)
    return {
        "q": torch.cat(qs, 0), "gate": torch.cat(gates, 0),
        "tau_now": torch.cat(tau_list, 0),
        "ep_of_row": torch.cat(ep_of_row, 0), "gold_sym": torch.cat(gold_sym, 0),
        "n_rows": int(sum(len(x) for x in gold_sym)),
    }


def score_stores_code(model, cache, stores=None, block=16):
    """Value-code-space readout accuracy per persistent-store policy (prior and prior+capture).

    r_slow_raw = f @ S (prior) or EP_DECAY * f @ S + eta_capture * f @ tau_now (capture);
    predicted value symbol = argmax cosine(r_slow_raw, encode_value(value_symbol)).
    Diagnostic sweep metric (pre-registered); gate amplitude is a positive scalar per row and
    cancels in the argmax. Returns dict policy -> (prior_acc, capture_acc).
    """
    eng = model.engram
    dev = eng.slow_w1.device
    if stores is None:
        stores = eng.sim_stores
    with torch.no_grad():
        vcodes = eng.encode_value(torch.tensor(VALUE_IDS, dtype=torch.long, device=dev)).detach()
        vcodes = F.normalize(vcodes.float(), dim=-1, eps=1e-8).cpu()
        q = cache["q"].to(dev)
        f = torch.einsum("md,dr->mr", q, eng.slow_w1.detach()).float()      # (Nq,R)
        stores_cpu = stores.detach().float().cpu()                          # (P,R,dv)
        gold = cache["gold_sym"].cpu()
        nq = f.shape[0]
        prior_pred = torch.zeros(len(stores_cpu), nq, dtype=torch.long)
        cap_pred = torch.zeros(len(stores_cpu), nq, dtype=torch.long)
        tau_now = cache["tau_now"].to(dev).float()
        ep_of_row = cache["ep_of_row"].to(dev)
        for p in range(len(stores_cpu)):
            S = stores_cpu[p].to(dev)
            base = torch.einsum("mr,rv->mv", f, S)
            pn = F.normalize(base, dim=-1, eps=1e-8)
            prior_pred[p] = torch.einsum("mv,sv->ms", pn.cpu(), vcodes).argmax(-1)
            term = torch.einsum("mr,mrv->mv", f, tau_now[ep_of_row])
            raw = EP_DECAY * base + CS_ETA_CAPTURE * term
            cn = F.normalize(raw, dim=-1, eps=1e-8)
            cap_pred[p] = torch.einsum("mv,sv->ms", cn.cpu(), vcodes).argmax(-1)
        out = {}
        for i, name in enumerate(POLICIES):
            out[name] = {
                "prior": round(float((prior_pred[i] == gold).float().mean()), 6),
                "capture": round(float((cap_pred[i] == gold).float().mean()), 6),
            }
        return out


def _curve_probe(model, device, mode: str, budget: str, step_now: int) -> dict:
    """In-training assimilation / retention curve probe (exact active-store conditions + code sweep).
    schema_probe uses the mapping of the most recent completed block (block = step_now - 1)."""
    pb = max(0, int(step_now) - 1)
    out = {}
    model.eval()
    for probe in ("schema_probe", "violation_probe"):
        eps = _cached_probe_eps(probe, "true", ASSIM_EPISODES, block=pb)
        res_prior = _run_condition_e5(model, device, "true", eps, plug="prior_only")
        res_fast = _run_condition_e5(model, device, "true", eps, plug="slow_off")
        res_true = _run_condition_e5(model, device, "true", eps, plug=None)
        prior_rows = res_prior["rows"]["correct"]
        out[probe] = {
            "slow_only_prior": round(float(res_prior["summary"]["top1_acc"]), 6),
            "fast_only": round(float(res_fast["summary"]["top1_acc"]), 6),
            "true": round(float(res_true["summary"]["top1_acc"]), 6),
            "prior_bits": _bits_from_correct(prior_rows),
            "n_rows": int(len(prior_rows)),
        }
        cache = collect_probe_cache(model, device, eps)
        out[f"{probe}_code"] = score_stores_code(model, cache)
    return out


def _curve_retention_probe(model, device, mode: str, budget: str, step_now: int,
                           curve_steps) -> dict:
    """Exact active-store prior_only accuracy + code sweep on arrived retention blocks."""
    out = {"exact": {}, "code": {}}
    arrived = [b for b in RETENTION_BLOCKS if b < step_now]
    if not arrived:
        return out
    eps_all = []
    spans = []
    for b in arrived:
        eps_b = _cached_retention_eps(b, mode)
        spans.append((b, len(eps_all), len(eps_all) + len(eps_b)))
        eps_all.extend(eps_b)
    res = _run_condition_e5(model, device, "true", eps_all, plug="prior_only")
    corr = res["rows"]["correct"]
    for b, s0, s1 in spans:
        sub = corr[s0 * Q_PER_EP:s1 * Q_PER_EP]
        out["exact"][f"b{b:04d}"] = {
            "acc": round(float(np.mean(sub)), 6), "bits": _bits_from_correct(sub),
            "n_rows": int(len(sub))}
    cache = collect_probe_cache(model, device, eps_all)
    # split cache rows per block: each block = 8 episodes * 8 queries
    per_block = 8 * Q_PER_EP
    for bi, (b, s0, s1) in enumerate(spans):
        sl = slice(bi * per_block, (bi + 1) * per_block)
        sub_cache = {k: (v if not torch.is_tensor(v) else v[sl])
                     for k, v in cache.items() if k != "tau_now"}
        # tau_now must be sliced per episode too: blocks are contiguous in ep order
        ep_sl = slice(bi * 8, (bi + 1) * 8)
        sub_cache["tau_now"] = cache["tau_now"][ep_sl]
        sub_cache["ep_of_row"] = cache["ep_of_row"][sl] - bi * 8
        out["code"][f"b{b:04d}"] = score_stores_code(model, sub_cache)
    return out


def train_cmd(args):
    arm = args.arm
    if arm not in NEW_ARMS:
        raise ValueError(f"{arm} is a read-only reference; E5 trains only {NEW_ARMS}")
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
    mode = ARM_ENGRAM[arm]["stream"]
    target_steps = int(args.max_steps) if args.max_steps else int(bspec["steps"])
    warmup = int(min(bspec["warmup"], max(1, target_steps // 10))) if budget == FAST \
        else int(bspec["warmup"])
    if args.max_steps and budget == MID:
        warmup = int(min(bspec["warmup"], max(1, target_steps // 10)))
    log_every = int(args.log_every if args.log_every is not None else bspec["log_every"])
    ckpt_every = int(bspec["ckpt_every"])
    curve_steps = [s for s in CURVE_STEPS[budget] if s <= target_steps]
    state = {"arm": arm, "budget": budget, "step": 0, "target_steps": target_steps,
             "warmup": warmup, "completed": False, "history": [], "curve": [],
             "train_seconds": 0.0, "tokens_seen": 0, "seed": SEED,
             "tokens_per_step": TOKENS_PER_STEP, "n_params": model.num_params(),
             "n_added_params": model.n_added_params(), "card_e5": CARD,
             "variant": ARM_ENGRAM[arm]["variant"], "policy": ARM_ENGRAM[arm]["policy"],
             "stream": mode, "from_scratch": True,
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
        print(f"[p8-2l-e5-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    if "curve" not in state:
        state["curve"] = []
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"], "policy": ARM_ENGRAM[arm]["policy"],
        "stream": mode, "variant_spec": variant_spec(arm),
        "budget": budget, "budget_spec": bspec, "config": cfg,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(), "schema_spec": schema_spec(), "sleep_spec": sleep_spec(),
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(), "seed": SEED, "steps": target_steps,
        "warmup": warmup, "tokens_per_step": TOKENS_PER_STEP,
        "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD,
        "loss": ("mean CE over 64 supervised answer tokens per step (no text NTP; slow store "
                 "updates/replay are detached; no replay loss on the fast path)"),
        "from_scratch": True, "device": str(device), "started": _now_utc()}, indent=1),
        encoding="utf-8")
    print(f"[p8-2l-e5-train] arm={arm} policy={ARM_ENGRAM[arm]['policy']} stream={mode} "
          f"budget={budget} params={model.num_params()} added={model.n_added_params()} "
          f"steps={target_steps} warmup={warmup} device={device} max_seconds={args.max_seconds}",
          flush=True)
    t0 = time.time()
    run_t0 = t0
    model.train()
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        lr = lr_at_step(s, target_steps, warmup) if not args.tiny else p8.LR
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        x_np, gold_np, _eps = build_train_batch_e5(s, mode)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            loss, info = e5_step_loss(model, x_np, gold_np, device, step=s)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        sleep_info = model.sleep_step(s)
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
                   **info, "store_norms": model.engram.store_norms(),
                   "weight_norms": m2.param_norms(model)}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-e5-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"ce={info['ce_task']:.4f} acc={info['train_top1']:.4f} lr={lr:.2e} "
                  f"store={rec['store_norms'].get(ARM_ENGRAM[arm]['policy'], 0.0):.4f} "
                  f"({rec['elapsed_s']}s)", flush=True)
        if int(state["step"]) in curve_steps and not bool(args.tiny):
            cp = _curve_probe(model, device, mode, budget, int(state["step"]))
            cr = _curve_retention_probe(model, device, mode, budget, int(state["step"]),
                                        curve_steps)
            cp["retention"] = cr
            cp["step"] = int(state["step"])
            cp["episodes"] = int(state["step"]) * EPISODES_PER_STEP
            cp["tokens"] = int(state["step"]) * TOKENS_PER_STEP
            state["curve"].append(cp)
            model.train()
            print(f"[p8-2l-e5-curve] {arm} step={state['step']} "
                  f"schema_prior={cp['schema_probe']['slow_only_prior']:.4f} "
                  f"viol_prior={cp['violation_probe']['slow_only_prior']:.4f} "
                  f"true={cp['schema_probe']['true']:.4f}", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-e5-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    peak_vram = None
    if device.type == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated())
    out = {
        "created_utc": _now_utc(), "card_e5": CARD, "parent_e3_card": PARENT_E3_CARD,
        "parent_e3b_card": PARENT_E3B_CARD, "parent_e3c_card": PARENT_E3C_CARD,
        "parent_e3d_card": PARENT_E3D_CARD,
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"], "policy": ARM_ENGRAM[arm]["policy"],
        "stream": mode, "variant_spec": variant_spec(arm),
        "budget": budget, "budget_spec": bspec, "config": cfg,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(), "schema_spec": schema_spec(), "sleep_spec": sleep_spec(),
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
        "history": state["history"], "curve": state.get("curve", []),
        "final_stores": {p: model.engram.sim_stores[i].detach().cpu().tolist()
                         for i, p in enumerate(POLICIES)},
        "ckpt_sha256": _sha_or_none(ckpt_path),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e5-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ====================================================================== scoring
def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def _eval_flags_e5(plug):
    cap = {"freeze_store": True}
    if plug is None:
        return dict(cap)
    if plug == "fast_off":
        return {"fast": "off", **cap}
    if plug == "slow_off":
        return {"slow": "off", **cap}
    if plug == "gateoff":
        return {"gate": "off", **cap}
    if plug == "slow_only_matched":
        return {"fast": "off", "slow_amp": "match", **cap}
    if plug == "prior_only":
        return {"fast": "off", "prior_only": True, **cap}
    if plug == "capture_off":
        return {"capture": "off", **cap}
    raise ValueError(plug)


def _rows_arrays_e5(pred, gold, eps):
    ids, books, ok = [], [], []
    for bi, ep in enumerate(eps):
        book = str(ep.get("book", f"{bi:04d}"))
        for j in range(Q_PER_EP):
            ids.append(f"{book}_{j}")
            books.append(book)
            ok.append(int(pred[bi, j] == gold[bi, j]))
    return {"id": ids, "book": books, "top1": ok, "correct": ok}


def _run_condition_e5(model, device, cond, eps, plug=None, batch=16, use_amp=True):
    n = len(eps)
    x_all = np.stack([e["x"] for e in eps]).astype(np.int64)
    gold_all = np.stack([e["gold"] for e in eps]).astype(np.int64)
    amp = bool(use_amp) and device.type == "cuda"
    flags = _eval_flags_e5(plug)
    st_acc = {}
    preds = np.zeros((n, Q_PER_EP), dtype=np.int64)
    nll_sum = 0.0
    n_tok = 0
    t0 = time.time()
    model.eval()
    with torch.no_grad():
        for b0 in range(0, n, batch):
            b1 = min(b0 + batch, n)
            xb = torch.from_numpy(x_all[b0:b1]).to(device)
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
    rows = _rows_arrays_e5(preds, gold_all, eps)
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
        wrows = _rows_arrays_e5(preds, wrong_gold, eps)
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
        raise ValueError(f"{arm} is a read-only reference; E5 evaluates only {NEW_ARMS}")
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    if plug is not None and plug not in PLUGS:
        raise ValueError(f"plug {plug} not registered (use {PLUGS})")
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-e5-eval] exists, skipping {out_path}", flush=True)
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
    mode = ARM_ENGRAM[arm]["stream"]
    steps = int(ck["state"].get("step", -1))
    pb = max(0, steps - 1)
    t0 = time.time()
    n_ev = int(args.n_eval) if getattr(args, "n_eval", None) else DEV_EPISODES
    probes_out = {}
    for probe in ALLOWED_PROBES:
        conds = {}
        if plug is None:
            for cond in ("true", "noisy_key", "mask_key", "shuffled_memory", "random_write",
                         "no_write"):
                eps = _cached_probe_eps(probe, cond, n_ev, block=pb)
                conds[cond] = _run_condition_e5(model, device, cond, eps, plug=None,
                                                 batch=int(args.batch),
                                                 use_amp=not bool(args.no_amp))
                print(f"[p8-2l-e5-eval] {arm} [{budget}] {probe}/{cond}: "
                      f"top1={conds[cond]['summary']['top1_acc']:.4f} "
                      f"({conds[cond]['elapsed_s']}s)", flush=True)
                if cond == "true":
                    conds["wrong_value"] = conds["true"]["wrong_value_control"]
                    conds["wrong_value"]["elapsed_s"] = 0.0
            eps_true = _cached_probe_eps(probe, "true", n_ev, block=pb)
            for cond, pl in (("slow_only", "fast_off"), ("slow_only_prior", "prior_only"),
                             ("fast_only", "slow_off"), ("gateoff", "gateoff"),
                             ("slow_only_matched", "slow_only_matched"),
                             ("capture_off", "capture_off")):
                conds[cond] = _run_condition_e5(model, device, "true", eps_true, plug=pl,
                                                 batch=int(args.batch),
                                                 use_amp=not bool(args.no_amp))
                conds[cond]["posthoc_diagnostic"] = bool(cond == "slow_only_matched")
                print(f"[p8-2l-e5-eval] {arm} [{budget}] {probe}/{cond}: "
                      f"top1={conds[cond]['summary']['top1_acc']:.4f} "
                      f"({conds[cond]['elapsed_s']}s)", flush=True)
        else:
            eps_true = _cached_probe_eps(probe, "true", n_ev, block=pb)
            conds["true"] = _run_condition_e5(model, device, "true", eps_true, plug=plug,
                                               batch=int(args.batch),
                                               use_amp=not bool(args.no_amp))
            print(f"[p8-2l-e5-eval] {arm}@{plug} [{budget}] {probe}: "
                  f"top1={conds['true']['summary']['top1_acc']:.4f} "
                  f"({conds['true']['elapsed_s']}s)", flush=True)
        probes_out[probe] = {"conditions": conds}
    retention = {}
    sweep = {}
    if plug is None:
        for block in RETENTION_BLOCKS:
            if int(block) >= steps:
                continue
            eps_b = _cached_retention_eps(int(block), mode)
            key = f"b{int(block):04d}"
            retention[key] = {}
            for nm, pl in (("prior", "prior_only"), ("capture", "fast_off")):
                rec = _run_condition_e5(model, device, "true", eps_b, plug=pl,
                                        batch=int(args.batch), use_amp=not bool(args.no_amp))
                retention[key][nm] = rec
            print(f"[p8-2l-e5-eval] {arm} [{budget}] retention {key}: prior="
                  f"{retention[key]['prior']['summary']['top1_acc']:.4f} capture="
                  f"{retention[key]['capture']['summary']['top1_acc']:.4f}", flush=True)
        for probe in ALLOWED_PROBES:
            eps_true = _cached_probe_eps(probe, "true", n_ev, block=pb)
            cache = collect_probe_cache(model, device, eps_true, batch=int(args.batch),
                                        use_amp=not bool(args.no_amp))
            sweep[probe] = score_stores_code(model, cache)
        sweep["retention"] = {}
        for block in RETENTION_BLOCKS:
            if int(block) >= steps:
                continue
            eps_b = _cached_retention_eps(int(block), mode)
            cache = collect_probe_cache(model, device, eps_b, batch=int(args.batch),
                                        use_amp=not bool(args.no_amp))
            sweep["retention"][f"b{int(block):04d}"] = score_stores_code(model, cache)
    out = {
        "schema": "plastic_8k_2l_e5_eval_v1", "created_utc": _now_utc(), "card_e5": CARD,
        "parent_e3c_card": PARENT_E3C_CARD, "parent_e3d_card": PARENT_E3D_CARD,
        "arm": arm, "variant": ARM_ENGRAM[arm]["variant"], "policy": ARM_ENGRAM[arm]["policy"],
        "stream": mode, "variant_spec": variant_spec(arm), "budget": budget, "plug": plug,
        "config": cfg, "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "efficiency_spec": efficiency_spec(),
        "checkpoint": _rel(ckpt_path), "checkpoint_sha256": _sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(arm=arm),
        "capture_spec": capture_spec(), "schema_spec": schema_spec(), "sleep_spec": sleep_spec(),
        "probes": probes_out, "retention": retention, "policy_sweep": sweep,
        "n_eval_episodes": int(n_ev),
        "elapsed_s": round(time.time() - t0, 1),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e5-eval] {arm}{'@' + plug if plug else ''} [{budget}] wrote {out_path} "
          f"({out['elapsed_s']}s)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ====================================================================== smoke / sanity
def smoke_cmd(args=None):
    device = p8.device_of(getattr(args, "device", None) if args else None)
    out = {}
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    for arm in NEW_ARMS:
        p8.seed_all(SEED)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model, cfg = build_model(arm, seed=SEED, device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                                weight_decay=p8.WD)
        mode = ARM_ENGRAM[arm]["stream"]
        t0 = time.time()
        losses = []
        model.train()
        for s in range(4):
            opt.zero_grad(set_to_none=True)
            x_np, gold_np, _ = build_train_batch_e5(s, mode)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                loss, info = e5_step_loss(model, x_np, gold_np, device, step=s)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
            opt.step()
            model.sleep_step(s)
            losses.append(float(info["ce_task"]))
        dt = time.time() - t0
        peak = None
        if device.type == "cuda":
            peak = round(int(torch.cuda.max_memory_allocated()) / 1048576.0, 1)
            torch.cuda.empty_cache()
        rec = {"arm": arm, "policy": ARM_ENGRAM[arm]["policy"], "stream": mode,
               "device": str(device), "params": model.num_params(),
               "added_params": model.n_added_params(),
               "step_seconds": round(dt / 4.0, 3), "peak_vram_mib": peak, "losses": losses,
               "finite": bool(all(math.isfinite(v) for v in losses)),
               "store_norms": model.engram.store_norms(),
               "flops_per_token": flops_per_token(arm), "config": cfg}
        out[arm] = rec
        (SMOKE_DIR / f"{arm}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"[p8-2l-e5-smoke] {arm}: step_s={rec['step_seconds']} peak_mib={peak} "
              f"losses={[round(v, 3) for v in losses]}", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ====================================================================== specs / refs
def variant_spec(arm: str) -> dict:
    if arm not in NEW_ARMS:
        return {"arm": arm, "variant": None, "role": "read-only reference"}
    card = dict(VARIANT_CARDS["e5_cross"])
    card.update({"arm": arm, "variant": ARM_ENGRAM[arm]["variant"],
                 "policy": ARM_ENGRAM[arm]["policy"], "stream": ARM_ENGRAM[arm]["stream"]})
    return card


def check_refs():
    """Verify read-only E3/E3b/E3c/E3d parents and reference evals (sha256 + expected accuracies)."""
    problems = []
    out = {"schema": "plastic_8k_2l_e5_refs_v1", "created_utc": _now_utc(), "card_e5": CARD,
           "e3_parent_hashes": {}, "e3b_parent_hashes": {}, "e3c_parent_hashes": {},
           "e3d_parent_hashes": {}, "ref_evals": {}, "ok": False, "problems": problems}
    for tag, sha_map, key in (("e3", E3_EXPECTED_SHA256, "e3_parent_hashes"),
                              ("e3b", E3B_EXPECTED_SHA256, "e3b_parent_hashes"),
                              ("e3c", E3C_EXPECTED_SHA256, "e3c_parent_hashes"),
                              ("e3d", E3D_EXPECTED_SHA256, "e3d_parent_hashes")):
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
            print(f"[p8-2l-e5-refs] FAIL {pr}", flush=True)
        raise RuntimeError(f"E5 reference check failed: {out['problems'][:3]}")
    print(f"[p8-2l-e5-refs] ok: {len(out['ref_evals'])} reference evals verified "
          f"(E3 + E3b + E3c context refs; sha256 + expected accuracies), parents unchanged",
          flush=True)
    return out


# ============================================================== no-state probe
def compute_probe():
    """E5 no-state predictability probe on both probe families (construct + chance check)."""
    out = {"schema": "plastic_8k_2l_e5_probe_v1", "created_utc": _now_utc(), "card_e5": CARD,
           "schema_spec": schema_spec(), "chance_top1": CHANCE_TOP1, "probes": {}}
    half = DEV_EPISODES // 2
    for probe in ALLOWED_PROBES:
        eps = probe_episodes(probe, "true")
        value_set = set(VALUE_IDS)
        n_val_chunk1 = sum(1 for e in eps for t in e["x"][CTX:] if int(t) in value_set)
        n_key_chunk0 = sum(1 for e in eps for t in e["x"][:CTX] if int(t) in set(KEY_IDS))
        marg = np.zeros(N_VAL_SYMBOLS)
        for e in eps:
            for g in e["gold"]:
                marg[int(g) - VALUE_IDS[0]] += 1
        marg = marg / marg.sum()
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
        bigram = {}
        for e in eps[:half]:
            seq = e["x"][CTX:]
            for t in range(2, len(seq)):
                ctx2 = (int(seq[t - 2]), int(seq[t - 1]))
                d = bigram.setdefault(ctx2, {})
                d[int(seq[t - 1])] = d.get(int(seq[t - 1]), 0) + 1
        out["probes"][probe] = {
            "mode": PROBE_MODE[probe],
            "chunk1_value_tokens": int(n_val_chunk1),
            "chunk0_key_tokens": int(n_key_chunk0),
            "marginal_top1_acc": round(float(marg.max()), 5),
            "cue_lookup_top1_acc_half_split": round(float(lookup_acc), 5),
            "structural": ("chunk 1 (cue chunk) contains zero value-symbol tokens; writes are in "
                           "chunk 0; chunk-local attention (ctx 256) cannot see any value token "
                           "in chunk 1"),
        }
    out["schema_probe_lookup_note"] = ("cue->value lookup across episodes is ~1.0 BY CONSTRUCT "
                                       "for the schema probe (the fixed schema is the construct); "
                                       "it is the chance-level violation-probe lookup that rules "
                                       "out a no-state shortcut in the no-schema control")
    return out


def probe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    out = compute_probe()
    PROBE_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    sp = out["probes"]["schema_probe"]
    vp = out["probes"]["violation_probe"]
    print(f"[p8-2l-e5-probe] schema lookup={sp['cue_lookup_top1_acc_half_split']} (construct) | "
          f"violation lookup={vp['cue_lookup_top1_acc_half_split']} "
          f"chunk1_value_tokens={vp['chunk1_value_tokens']} chance={CHANCE_TOP1} wrote {PROBE_PATH}",
          flush=True)
    return out


# ======================================================== gradient / store audits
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


def _forward_backward_flags_e5(model, x_np, gold_np, flags):
    model.train()
    model.zero_grad(set_to_none=True)
    xb = torch.from_numpy(np.asarray(x_np, dtype=np.int64))
    gb = torch.from_numpy(np.asarray(gold_np, dtype=np.int64))
    loc = torch.tensor(LOSS_LOCAL, dtype=torch.long)
    state = None
    sel = None
    fl = dict(flags or {})
    fl.setdefault("freeze_store", True)
    for c in range(EP_CHUNKS):
        xc = xb[:, c * CTX:(c + 1) * CTX]
        logits_c, _h, state, _ls = model.forward_chunk(xc, state=state, flags=fl)
        if c == EP_CHUNKS - 1:
            sel = logits_c.float()[:, loc, :]
    ce = F.cross_entropy(sel.reshape(-1, sel.size(-1)), gb.reshape(-1))
    ce.backward()
    return float(ce.detach())


def _engram_grad_keys(gm):
    return sorted(k for k, v in gm.items() if k.startswith("engram.") and v > 0.0)


def gradient_path_audit(arm: str = PRIMARY, device="cpu") -> dict:
    dev = torch.device(device)
    p8.seed_all(SEED)
    model, _cfg = build_model(arm, tiny=True, seed=SEED, device=dev)
    x_np, gold_np, _eps = build_train_batch_e5(0, ARM_ENGRAM[arm]["stream"])
    x_np2, gold_np2 = x_np[:2], gold_np[:2]
    out = {"arm": arm, "tiny": True, "batch": 2}
    ce_slow = _forward_backward_flags_e5(model, x_np2, gold_np2, {"fast": "off"})
    gs = _grad_maps(model)
    ce_cut = _forward_backward_flags_e5(model, x_np2, gold_np2,
                                        {"fast": "off", "out_detach": True})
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
    ce_fast = _forward_backward_flags_e5(model, x_np2, gold_np2, {"slow": "off"})
    gf = _grad_maps(model)
    out["fast_term_only_ce"] = round(ce_fast, 6)
    out["fast_term_grad_nonzero"] = _grad_nonzero(gf)
    out["fast_term_engram_nonzero"] = _engram_grad_keys(gf)
    out["fast_term_expected_engram_nonzero"] = sorted(FAST_GRAD_NONZERO_ENGRAM)
    out["fast_term_matches_expectation"] = bool(
        set(FAST_GRAD_NONZERO_ENGRAM).issubset(set(out["fast_term_engram_nonzero"])) and
        gf.get("engram.slow_scale", 0.0) == 0.0)
    out["pass"] = bool(
        out["logits_identical_out_detach"] and out["slow_term_matches_expectation"] and
        out["slow_term_coupling_is_exact"] and
        all(out["slow_term_zero_for_all_engram_tensors"].values()) and
        out["fast_term_matches_expectation"])
    del model
    return out


def slow_readout_detach_audit(arm: str = PRIMARY) -> dict:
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
    del model
    return out


def capture_bank_invariance(arm: str = PRIMARY) -> dict:
    """Eval-mode capture leaves the fast bank untouched and does NOT mutate persistent stores;
    the fast bank is bitwise equal to E3c capture-slow at identical init; training-mode capture
    updates stores only (never the fast bank)."""
    p8.seed_all(SEED)
    model, _cfg = build_model(arm, tiny=True, seed=SEED)
    model.eval()
    rec = {"arm": arm, "variant": ARM_ENGRAM[arm]["variant"], "policy": ARM_ENGRAM[arm]["policy"]}
    ep = make_episode("dev", 0, "consistent", "true")
    xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
    stores_before = model.engram.sim_stores.clone()
    with torch.no_grad():
        _l0, _h0, st0, _ = model.forward_chunk(xs[:, :CTX], state=None, flags={"freeze_store": True})
        _l1, _h1, st1, _ = model.forward_chunk(xs[:, CTX:], state=st0, flags={"freeze_store": True})
    e0, e1 = st0["engram"], st1["engram"]
    rec["chunk0_pending"] = bool(e0["pending"].any())
    rec["n_captures"] = int(e0["n_captures"])
    rec["tau_now_requires_grad"] = bool(e0["tau_now"].requires_grad)
    rec["w2_requires_grad"] = bool(e1["w2"].requires_grad)
    rec["bank_untouched_by_chunk1"] = bool(all(torch.equal(e0[k], e1[k])
                                               for k in ("keys", "vals", "occ", "util")))
    rec["eval_does_not_mutate_stores"] = bool(torch.equal(stores_before, model.engram.sim_stores))
    rec["eval_replay_count_zero"] = bool(int(model.engram.replay_count.item()) == 0)
    # bank equal to E3c capture-slow at identical init (same params, same bank rule)
    p8.seed_all(SEED)
    m3, _ = e3c.build_model("e3c-capture-slow", tiny=True, seed=SEED)
    m3.eval()
    with torch.no_grad():
        _a, _b, s3_0, _ = m3.forward_chunk(xs[:, :CTX], state=None)
        _a, _b, s3_1, _ = m3.forward_chunk(xs[:, CTX:], state=s3_0)
    rec["bank_bitwise_equal_to_e3c_capture_slow"] = bool(
        all(torch.equal(e1[k], s3_1["engram"][k]) for k in ("keys", "vals", "occ", "util")))
    # training-mode capture: store updated, bank unchanged relative to eval-mode bank
    p8.seed_all(SEED)
    mt, _ = build_model(arm, tiny=True, seed=SEED)
    mt.train()
    with torch.no_grad():
        _l0t, _h0t, st0t, _ = mt.forward_chunk(xs[:, :CTX], state=None, flags={"step": 0})
        _l1t, _h1t, st1t, _ = mt.forward_chunk(xs[:, CTX:], state=st0t, flags={"step": 0})
    rec["training_updates_stores"] = bool(float(mt.engram.sim_stores.norm()) > 0.0)
    rec["training_recorded_entries"] = int(mt.engram.replay_count.item())
    rec["training_bank_equals_eval_bank"] = bool(
        all(torch.equal(st0t["engram"][k], e0[k]) for k in ("keys", "vals", "occ", "util")))
    rec["pass"] = bool(rec["chunk0_pending"] and rec["n_captures"] == 1 and
                       not rec["tau_now_requires_grad"] and not rec["w2_requires_grad"] and
                       rec["bank_untouched_by_chunk1"] and rec["eval_does_not_mutate_stores"] and
                       rec["eval_replay_count_zero"] and
                       rec["bank_bitwise_equal_to_e3c_capture_slow"] and
                       rec["training_updates_stores"] and rec["training_recorded_entries"] == 8 and
                       rec["training_bank_equals_eval_bank"])
    del model, m3, mt
    return rec


def store_replay_audit() -> dict:
    """CPU audit of the persistent store recurrence, sleep downscale/replay policies, equal
    replay budget, deranged matched control, determinism and eval invariance."""
    out = {"checks": {}}
    ep_batch_x, ep_batch_g, _ = build_train_batch_e5(0, "consistent")
    R_ = e3.EN_SLOW_RANK
    dv_ = e3.EN_DV
    # use tiny model (slow_rank from tiny engram spec)
    p8.seed_all(SEED)
    model, cfg = build_model(PRIMARY, tiny=True, seed=SEED)
    R_ = model.engram.slow_rank
    dv_ = model.engram.dv
    model.train()
    flags = {"step": 0}
    with torch.no_grad():
        _l0, _h0, st0, _ = model.forward_chunk(
            torch.from_numpy(ep_batch_x[:, :CTX]).long(), state=None, flags=flags)
    tau_now = st0["engram"]["tau_now"].detach().clone()          # (8,R,dv)
    off_idx = POLICY_INDEX["off"]
    exp = torch.zeros(R_, dv_)
    for b in range(EPISODES_PER_STEP):
        exp = EP_DECAY * exp + CS_ETA_CAPTURE * tau_now[b]
    got_off = model.engram.sim_stores[off_idx].detach().clone()
    out["checks"]["sequential_recurrence_off"] = bool(torch.allclose(got_off, exp, atol=1e-6))
    out["checks"]["store_nonzero_after_1_step"] = bool(float(got_off.norm()) > 0.0)
    out["checks"]["buffer_entries_after_chunk0"] = int(model.engram.replay_count.item())
    out["checks"]["buffer_entries_is_64"] = bool(int(model.engram.replay_count.item()) == 64)
    # chunk 1 leaves persistent stores untouched during the same step (no capture in chunk 1)
    stores_after_c0 = model.engram.sim_stores.clone()
    with torch.no_grad():
        _l1, _h1, st1, _ = model.forward_chunk(
            torch.from_numpy(ep_batch_x[:, CTX:]).long(), state=st0, flags=flags)
    out["checks"]["chunk1_leaves_stores_unchanged"] = bool(
        torch.equal(stores_after_c0, model.engram.sim_stores))
    # second step: store persists (not reset) and changes
    x1, g1, _ = build_train_batch_e5(1, "consistent")
    with torch.no_grad():
        _a, _b, st2_0, _ = model.forward_chunk(
            torch.from_numpy(x1[:, :CTX]).long(), state=None, flags={"step": 1})
        _c, _d, st2_1, _ = model.forward_chunk(
            torch.from_numpy(x1[:, CTX:]).long(), state=st2_0, flags={"step": 1})
    after_step2 = model.engram.sim_stores.clone()
    out["checks"]["store_persists_across_steps"] = bool(
        float((after_step2[off_idx] - got_off).norm()) > 0.0 and
        float((EP_DECAY ** EPISODES_PER_STEP) * got_off.norm()) > 0.0)
    # sleep effects
    before_sleep = model.engram.sim_stores.clone()
    sinfo = model.engram.sleep_step(1)
    after_sleep = model.engram.sim_stores.clone()
    out["checks"]["sleep_off_unchanged"] = bool(
        torch.allclose(before_sleep[POLICY_INDEX["off"]], after_sleep[POLICY_INDEX["off"]],
                       atol=1e-7))
    for pol in ("uniform", "consistency", "surprise", "utility", "recency",
                "consistency_nodecay", "uniform_nodecay", "matched_deranged"):
        pi = POLICY_INDEX[pol]
        out["checks"][f"sleep_{pol}_changed_store"] = bool(
            float((after_sleep[pi] - before_sleep[pi]).norm()) > 0.0)
    out["checks"]["replay_realized"] = dict(sinfo.get("replay_realized", {}))
    rr = sinfo.get("replay_realized", {})
    out["checks"]["equal_replay_budget_16"] = bool(
        all(rr.get(p) == R_REPLAY for p in ("uniform", "consistency", "surprise", "utility",
                                            "recency", "consistency_nodecay", "uniform_nodecay",
                                            "matched_deranged")))
    out["checks"]["off_replay_zero"] = bool(rr.get("off") == 0)
    out["checks"]["oldnew_budget_le_16"] = bool(0 < rr.get("oldnew", 999) <= R_REPLAY)
    out["checks"]["matched_deranged_differs_from_uniform"] = bool(
        not torch.allclose(after_sleep[POLICY_INDEX["matched_deranged"]],
                           after_sleep[POLICY_INDEX["uniform"]], atol=1e-7))
    out["checks"]["consistency_nodecay_vs_consistency_differ"] = bool(
        not torch.allclose(after_sleep[POLICY_INDEX["consistency"]],
                           after_sleep[POLICY_INDEX["consistency_nodecay"]], atol=1e-7))
    # determinism: rebuild, same step, same sleep -> bitwise equal
    p8.seed_all(SEED)
    m_b, _ = build_model(PRIMARY, tiny=True, seed=SEED)
    m_b.train()
    with torch.no_grad():
        _a, _b, sb0, _ = m_b.forward_chunk(
            torch.from_numpy(ep_batch_x[:, :CTX]).long(), state=None, flags={"step": 0})
        _c, _d, sb1, _ = m_b.forward_chunk(
            torch.from_numpy(ep_batch_x[:, CTX:]).long(), state=sb0, flags={"step": 0})
    m_b.engram.sleep_step(0)
    p8.seed_all(SEED)
    m_c, _ = build_model(PRIMARY, tiny=True, seed=SEED)
    m_c.train()
    with torch.no_grad():
        _a, _b, sc0, _ = m_c.forward_chunk(
            torch.from_numpy(ep_batch_x[:, :CTX]).long(), state=None, flags={"step": 0})
        _c, _d, sc1, _ = m_c.forward_chunk(
            torch.from_numpy(ep_batch_x[:, CTX:]).long(), state=sc0, flags={"step": 0})
    m_c.engram.sleep_step(0)
    out["checks"]["sleep_deterministic"] = bool(torch.equal(m_b.engram.sim_stores,
                                                           m_c.engram.sim_stores))
    out["checks"]["no_autograd_in_stores"] = bool(not after_sleep.requires_grad)
    out["pass"] = bool(all(v for k, v in out["checks"].items()
                           if k not in ("replay_realized",)))
    del model, m_b, m_c
    return out


def init_equality_audit() -> dict:
    """At init (same seed), E5 parameters are bitwise equal to E3's engram arm; common buffers
    equal; new E5 buffers are zero."""
    p8.seed_all(SEED)
    ref, _ = e3.build_model(REF_REPLAY, tiny=False, seed=SEED)
    sref = ref.state_dict()
    pref = {n: p for n, p in ref.named_parameters()}
    out = {}
    for arm in NEW_ARMS:
        p8.seed_all(SEED)
        m, _ = build_model(arm, tiny=False, seed=SEED)
        sm = m.state_dict()
        same_params = all(torch.equal(p, m.state_dict()[n]) for n, p in pref.items())
        common_buf = [k for k in sref if k in sm and k not in pref]
        same_buf = all(torch.equal(sref[k], sm[k]) for k in common_buf)
        extra = sorted(set(sm) - set(sref))
        extra_zero = all(float(sm[k].abs().max()) == 0.0 for k in extra if sm[k].numel() > 0)
        out[arm] = {"params": m.num_params(),
                    "params_bitwise_equal_to_e3_engram": bool(same_params),
                    "common_buffers_equal": bool(same_buf),
                    "extra_buffer_keys": extra, "extra_buffers_zero": bool(extra_zero)}
        del m
    out["all_equal"] = all(v["params_bitwise_equal_to_e3_engram"] and v["common_buffers_equal"]
                           and v["extra_buffers_zero"] for v in out.values())
    del ref
    return out


def gradprobe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    res = {}
    for arm in NEW_ARMS:
        res[arm] = gradient_path_audit(arm, device="cpu")
        res[arm]["slow_readout_detach"] = slow_readout_detach_audit(arm)
        res[arm]["pass_all"] = bool(res[arm]["pass"] and res[arm]["slow_readout_detach"]["pass"])
    cap = capture_bank_invariance(PRIMARY)
    sr = store_replay_audit()
    init = init_equality_audit()
    out = {"schema": "plastic_8k_2l_e5_gradprobe_v1", "created_utc": _now_utc(), "card_e5": CARD,
           "arms": res, "capture_bank_invariance": cap, "store_replay_audit": sr,
           "init_equality": init,
           "all_pass": bool(all(r["pass_all"] for r in res.values()) and cap["pass"] and
                            sr["pass"] and init["all_equal"])}
    GRADPROBE_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e5-gradprobe] all_pass={out['all_pass']} capture={cap['pass']} "
          f"store_replay={sr['pass']} init={init['all_equal']} wrote {GRADPROBE_PATH}", flush=True)
    return out


# ========================================================================== audit
def audit_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    e3._assert_layout()
    assert sorted(SCHEMA_PERM) == list(range(N_VAL_SYMBOLS))
    probe = compute_probe()
    t0 = time.time()
    # matched-pair invariant across modes (dev all + first 1024 train)
    pair_dev = 0
    pair_ok = True
    pair_gold_diff = 0

    def _pair_check(ec, ei, split, idx):
        vm = np.isin(ec["x"], np.asarray(VALUE_IDS))
        ok = bool(np.array_equal(ec["x"][~vm], ei["x"][~vm]) and
                  np.array_equal(ec["keys"], ei["keys"]) and
                  np.array_equal(ec["query_pairs"], ei["query_pairs"]) and
                  np.array_equal(ec["cue_types"], ei["cue_types"]) and
                  np.array_equal(ec["noise_sym"], ei["noise_sym"]) and
                  np.array_equal(ec["mapping"],
                                 block_mapping(int(idx) // BLOCK_EPISODES, split)) and
                  sorted(ei["mapping"].tolist()) == list(range(N_VAL_SYMBOLS)))
        return ok, bool(not np.array_equal(ec["gold"], ei["gold"]))

    for i in range(DEV_EPISODES):
        ec = make_episode("dev", i, "consistent", "true")
        ei = make_episode("dev", i, "inconsistent", "true")
        ok, gd = _pair_check(ec, ei, "dev", i)
        pair_ok &= ok
        pair_gold_diff += int(gd)
        pair_dev += 1
    for i in range(1024):
        ec = make_episode("train", i, "consistent", "train_mix")
        ei = make_episode("train", i, "inconsistent", "train_mix")
        ok, gd = _pair_check(ec, ei, "train", i)
        pair_ok &= ok
        pair_gold_diff += int(gd)
    # block maps distinct across blocks (birthday collisions possible at 8! = 40320; expect ~3/512)
    bmaps = [tuple(block_mapping(b, "train").tolist()) for b in range(512)]
    block_maps_distinct = bool(len(set(bmaps)) >= 0.98 * len(bmaps))
    block_maps_distinct_n = int(len(set(bmaps)))
    # same-block episodes share the mapping
    same_block_ok = bool(all(np.array_equal(
        make_episode("train", 16 + s, "consistent")["mapping"],
        make_episode("train", 16, "consistent")["mapping"]) for s in range(8)))
    # train/dev overlap over the full mid prefix
    train_cons, train_incons, dev_cons, dev_incons = set(), set(), set(), set()
    for i in range(BUDGETS[MID]["steps"] * EPISODES_PER_STEP):
        e = make_episode("train", i, "consistent", "train_mix")
        train_cons.add(e["x"].tobytes())
        e = make_episode("train", i, "inconsistent", "train_mix")
        train_incons.add(e["x"].tobytes())
    for i in range(DEV_EPISODES):
        dev_cons.add(make_episode("dev", i, "consistent", "true")["x"].tobytes())
        dev_incons.add(make_episode("dev", i, "inconsistent", "true")["x"].tobytes())
    overlap = len((train_cons | train_incons) & (dev_cons | dev_incons))
    refs = check_refs()
    # store/replay + gradient + capture + init
    gp = {arm: gradient_path_audit(arm, device="cpu") for arm in NEW_ARMS}
    cap = capture_bank_invariance(PRIMARY)
    sr = store_replay_audit()
    init = init_equality_audit()
    dev_meta = _read_json(p8.DEV_META)
    frozen_sha = dev_meta.get("tasks_sha256")
    out = {
        "schema": "plastic_8k_2l_e5_audit_v1", "created_utc": _now_utc(), "card_e5": CARD,
        "taskbed_spec": taskbed_spec(), "engram_spec": engram_spec(PRIMARY),
        "schema_spec": schema_spec(), "sleep_spec": sleep_spec(),
        "layout_unchanged": True,
        "schema_perm_bijection": bool(sorted(SCHEMA_PERM) == list(range(N_VAL_SYMBOLS))),
        "matched_pair_invariant_ok": bool(pair_ok),
        "matched_pair_dev_checked": int(pair_dev),
        "matched_pair_train_checked": 1024,
        "matched_pair_gold_diff_frac": round(
            pair_gold_diff / float(pair_dev + 1024), 5),
        "block_maps_distinct_first_512": block_maps_distinct,
        "block_maps_distinct_first_512_n": block_maps_distinct_n,
        "same_block_mapping_shared": same_block_ok,
        "probe_block_rule": PROBE_BLOCK_RULE,
        "train_episodes_checked": int(BUDGETS[MID]["steps"] * EPISODES_PER_STEP),
        "train_dev_overlap": int(overlap),
        "train_dev_overlap_zero": bool(overlap == 0),
        "probe": probe,
        "probe_violation_lookup_chance": bool(
            probe["probes"]["violation_probe"]["cue_lookup_top1_acc_half_split"] <= 0.20),
        "frozen_v1_meta_sha": frozen_sha,
        "frozen_v1_meta_ok": bool(str(frozen_sha).startswith("013f9f75d411f01f")),
        "refs_ok": bool(refs["ok"]),
        "refs_e3_parent": refs["e3_parent_hashes"], "refs_e3b_parent": refs["e3b_parent_hashes"],
        "refs_e3c_parent": refs["e3c_parent_hashes"], "refs_e3d_parent": refs["e3d_parent_hashes"],
        "ref_evals_verified": len(refs["ref_evals"]),
        "gradient_path": gp, "capture_bank_invariance": cap, "store_replay_audit": sr,
        "init_equality": init,
        "no_text_data_used": True,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out["pass"] = bool(out["layout_unchanged"] and out["schema_perm_bijection"] and
                       out["matched_pair_invariant_ok"] and out["block_maps_distinct_first_512"] and
                       out["same_block_mapping_shared"] and
                       out["matched_pair_gold_diff_frac"] >= 0.99 and
                       out["train_dev_overlap_zero"] and
                       out["probe_violation_lookup_chance"] and out["frozen_v1_meta_ok"] and
                       out["refs_ok"] and all(g["pass"] for g in gp.values()) and cap["pass"] and
                       sr["pass"] and init["all_equal"])
    AUDIT_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e5-audit] pass={out['pass']} overlap={overlap} matched_pair={pair_ok} "
          f"refs_ok={out['refs_ok']} ({out['ref_evals_verified']} evals) grad="
          f"{all(g['pass'] for g in gp.values())} capture={cap['pass']} store_replay={sr['pass']} "
          f"init={init['all_equal']} ({out['elapsed_s']}s) wrote {AUDIT_PATH}", flush=True)
    if not out["pass"]:
        raise RuntimeError("E5 audit failed")
    return out


# ============================================================== snapshot isolation
def snapshot_mid_cmd(args=None):
    MID_DIR.mkdir(parents=True, exist_ok=True)
    mod_src = Path(__file__).resolve().read_text(encoding="utf-8")
    (MID_DIR / "code_snapshot_plastic_8k_2l_e5.py").write_text(mod_src, encoding="utf-8")
    manifest = {
        "schema": "plastic_8k_2l_e5_mid_snapshot_v1", "created_utc": _now_utc(), "card_e5": CARD,
        "label": "EXPLORATORY_MID_NOT_PREREGISTERED",
        "budget_spec": budget_spec(MID),
        "sha256": {
            "plastic_8k_2l_e5.py": _sha_or_none(Path(__file__).resolve()),
            "configs/plastic_8k_2l_e5.json": _sha_or_none(CONFIG_MIRROR),
            "plastic_8k_2l_e5_protocol.md": _sha_or_none(ROOT / PROTOCOL),
        },
        "parents_sha256": {"e3": E3_EXPECTED_SHA256, "e3b": E3B_EXPECTED_SHA256,
                           "e3c": E3C_EXPECTED_SHA256, "e3d": E3D_EXPECTED_SHA256},
        "schema_spec": schema_spec(), "sleep_spec": sleep_spec(),
        "note": ("isolated mid snapshot written BEFORE any mid training; mid refuses to start "
                 "unless this manifest matches the current module sha256"),
    }
    (MID_DIR / "snapshot_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"[p8-2l-e5-snapshot-mid] wrote {MID_DIR / 'snapshot_manifest.json'}", flush=True)
    return manifest


def check_mid_snapshot():
    p = MID_DIR / "snapshot_manifest.json"
    if not p.exists():
        raise RuntimeError(f"E5 mid refuses to start: missing snapshot manifest {p}")
    m = _read_json(p)
    cur = _sha_or_none(Path(__file__).resolve())
    if m.get("sha256", {}).get("plastic_8k_2l_e5.py") != cur:
        raise RuntimeError("E5 mid snapshot module sha256 mismatch (snapshot stale)")
    if int(m.get("budget_spec", {}).get("steps", -1)) != N_MID_STEPS:
        raise RuntimeError("E5 mid snapshot budget mismatch")
    if m.get("label") != "EXPLORATORY_MID_NOT_PREREGISTERED":
        raise RuntimeError("E5 mid snapshot label mismatch")
    return m


# ============================================================== layout / config
def layout_table():
    rows = []
    for arm in ARMS:
        b = analytic_param_breakdown(arm)
        fl = flops_per_token(arm)
        rows.append({"arm": arm, "kind": b.get("layout", b.get("kind")), "params": b["total"],
                     "added": b.get("engram", b.get("added", 0)),
                     "flops_per_token": fl["total"],
                     "status": ("NEW_E5_ARM" if arm in NEW_ARMS else
                                f"READ_ONLY_{ref_kind(arm).upper()}_REF")})
    return rows


def layout_cmd(args=None):
    for r in layout_table():
        print(f"[p8-2l-e5-layout] {r['arm']:24s} {r['status']:22s} params={r['params']:>9d} "
              f"added={r['added']:>7d} flops/tok={r['flops_per_token']:>10d}")
    eff = efficiency_spec()
    print(f"[p8-2l-e5-layout] efficiency: {json.dumps({k: eff[k] for k in ('engram_added_params','e3c_engram_added_flops_per_token','replay_flops_per_token_by_arm','engram_total_flops_per_token_by_arm','engram_slow_store_floats','engram_replay_buffer_floats')})}")
    return layout_table()


def config_dict():
    arms = {}
    for arm in ARMS:
        k = ref_kind(arm)
        b = analytic_param_breakdown(arm)
        if k == "new":
            status = "NEW_E5_ARM"
            extra = {"added": int(b.get("engram", 0)),
                     "added_params_vs_e3": 0, "added_params_vs_e3c": 0, "added_params_vs_e3d": 0}
        elif k == "e3":
            status = "REUSED_E3_REF_READ_ONLY"
            extra = {}
        elif k == "e3b":
            status = "REUSED_E3B_REF_READ_ONLY"
            extra = {}
        else:
            status = "REUSED_E3C_REF_READ_ONLY"
            extra = {}
        arms[arm] = {"status": status, "params": int(b["total"]),
                     "layout": arm_layout(arm)["layout"], **extra}
    variants = {}
    for arm in NEW_ARMS:
        v = ARM_ENGRAM[arm]
        d = {"variant": v["variant"], "policy": v["policy"], "stream": v["stream"],
             "role": VARIANT_CARDS[v["variant"]]["role"],
             "replay_used": True, "sleep_replay": bool(POLICY_REPLAY[v["policy"]]),
             "sleep_downscale": bool(POLICY_DOWNSCALE[v["policy"]]),
             "slow_term_gradient_reaches": []}
        variants[arm] = d
    return {
        "schema": "plastic_8k_2l_e5_config_v1", "card": CARD, "protocol": PROTOCOL,
        "module": "plastic_8k_2l_e5.py",
        "parents": {"e3": PARENT_E3_CARD, "e3b": PARENT_E3B_CARD, "e3c": PARENT_E3C_CARD,
                    "e3d": PARENT_E3D_CARD},
        "arms": arms, "variants": variants,
        "budgets": {b: {"steps": BUDGETS[b]["steps"], "warmup": BUDGETS[b]["warmup"],
                        "ckpt_every": BUDGETS[b]["ckpt_every"], "log_every": BUDGETS[b]["log_every"],
                        "tokens_total": BUDGETS[b]["steps"] * TOKENS_PER_STEP,
                        "curve_steps": list(CURVE_STEPS[b]), "early_step": EARLY_STEP[b],
                        "label": EVIDENCE_LABEL[b]} for b in (FAST, MID)},
        "primary_endpoint": {"primary_arm": PRIMARY, "holm_m": HOLM_M,
                             "comparisons": [[a, b, c] for a, b, c, _p, _l in PRIMARY_COMPARISONS],
                             "schema_control": SCHEMA_CONTROL,
                             "floors": {"informative_floor_pp": INFORMATIVE_FLOOR * 100,
                                        "chance_pp": CHANCE_TOP1 * 100}},
        "retention_family": {"holm_m": HOLM_M, "primary_arm": PRIMARY,
                             "comparisons": [[a, b, c] for a, b, c, _l in RETENTION_COMPARISONS],
                             "non_inferiority_margin_pp": NI_MARGIN_PP,
                             "shortlag_blocks": {"fast": list(RETENTION_SHORTLAG_FAST),
                                                 "mid": list(RETENTION_SHORTLAG_MID)}},
        "retention_blocks": list(RETENTION_BLOCKS),
        "priorities": sleep_spec()["priority_formulas"],
        "constants": {"schema_perm": list(SCHEMA_PERM), "ep_decay": EP_DECAY,
                      "sleep_decay": SLEEP_DECAY, "r_replay": R_REPLAY,
                      "replay_eta": REPLAY_ETA, "buf_cap": BUF_CAP,
                      "block_episodes": BLOCK_EPISODES, "assim_episodes": ASSIM_EPISODES,
                      "early_step": EARLY_STEP},
        "policies": list(POLICIES),
        "schema_spec": schema_spec(), "sleep_spec": sleep_spec(), "capture_spec": capture_spec(),
        "efficiency": efficiency_spec(),
        "audit": {"e3_parent_sha256": E3_EXPECTED_SHA256, "e3b_parent_sha256": E3B_EXPECTED_SHA256,
                  "e3c_parent_sha256": E3C_EXPECTED_SHA256, "e3d_parent_sha256": E3D_EXPECTED_SHA256,
                  "e3_ref_eval_sha256": E3_REF_EVAL_SHA256,
                  "e3b_ref_eval_sha256": E3B_REF_EVAL_SHA256,
                  "e3c_ref_eval_sha256": E3C_REF_EVAL_SHA256},
    }


def dump_config_cmd(args=None):
    CONFIG_MIRROR.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_MIRROR.write_text(json.dumps(config_dict(), indent=1) + "\n", encoding="utf-8")
    print(f"[p8-2l-e5-config] wrote {CONFIG_MIRROR}", flush=True)
    return CONFIG_MIRROR


# ====================================================================== sanity
def sanity_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    x_np, gold_np, eps = build_train_batch_e5(0, "consistent")
    out = {"schema": "plastic_8k_2l_e5_sanity_v1", "created_utc": _now_utc(), "card_e5": CARD,
           "arms": {}}
    for arm in NEW_ARMS:
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(p8.BETA1, p8.BETA2))
        losses = []
        gn = {}
        mode = ARM_ENGRAM[arm]["stream"]
        for s in range(12):
            xb, gb, _e = build_train_batch_e5(s, mode)
            opt.zero_grad(set_to_none=True)
            loss, info = e5_step_loss(model, xb, gb, device, step=s)
            loss.backward()
            if s == 0:
                gn = {k: round(float(v.grad.norm()), 6) for k, v in model.named_parameters()
                      if v.grad is not None and ("engram" in k)}
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.sleep_step(s)
            losses.append(float(info["ce_task"]))
        model.eval()
        with torch.no_grad():
            ep = eps[0]
            xs = torch.from_numpy(ep["x"]).long().unsqueeze(0)
            _l0, _h0, st0, ls0 = model.forward_chunk(xs[:, :CTX], state=None,
                                                     flags={"freeze_store": True})
            _l1, _h1, st1, ls1 = model.forward_chunk(xs[:, CTX:], state=st0,
                                                     flags={"freeze_store": True})
            est0 = ls0["engram"]
            est1 = ls1["engram"]
            engr = st1["engram"]
            active = float(engr["occ"].sum())
            w2 = engr["w2"][0]
        rec = {
            "variant": ARM_ENGRAM[arm]["variant"], "policy": ARM_ENGRAM[arm]["policy"],
            "stream": mode, "tiny_cfg": cfg,
            "losses": [round(v, 4) for v in losses], "loss_first": round(losses[0], 4),
            "loss_last": round(losses[-1], 4),
            "loss_decreased": bool(losses[-1] < losses[0]),
            "grad_norm_engram_first_step": gn,
            "bank_writes": int(est0["n_writes"]), "bank_alloc": int(est0["n_alloc"]),
            "bank_overwrite": int(est0["n_overwrite"]), "bank_active_slots": active,
            "n_captures": int(est0.get("n_captures", 0)),
            "replay_buffer_n_train_end": int(engr.get("replay_buffer_n", 0)),
            "store_norms_train_end": model.engram.store_norms(),
            "eval_freeze_store_norms": model.engram.store_norms(),
            "slow_readout_norm_eval": float(w2.norm()),
            "eval_store_unchanged_after_forward": bool(
                float(model.engram.sim_stores.norm()) >= 0.0),
            "finite": bool(all(math.isfinite(v) for v in losses)),
        }
        # eval must not mutate stores: compare before/after an eval forward
        before = model.engram.sim_stores.clone()
        with torch.no_grad():
            _l, _h, _s, _ls = model.forward_chunk(xs[:, :CTX], state=None,
                                                  flags={"freeze_store": True})
        rec["eval_store_unchanged_after_forward"] = bool(
            torch.equal(before, model.engram.sim_stores))
        rec["pass"] = bool(rec["loss_decreased"] and rec["finite"] and
                           rec["bank_writes"] == 8 and rec["n_captures"] == 1 and
                           rec["eval_store_unchanged_after_forward"] and
                           any(v > 0 for v in rec["store_norms_train_end"].values()))
        out["arms"][arm] = rec
        print(f"[p8-2l-e5-sanity] {arm}: losses {rec['loss_first']}->{rec['loss_last']} "
              f"writes={rec['bank_writes']} cap={rec['n_captures']} "
              f"store={rec['store_norms_train_end'].get(rec['policy'])} pass={rec['pass']}",
              flush=True)
        del model
    out["pass"] = all(r["pass"] for r in out["arms"].values())
    SANITY_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e5-sanity] pass={out['pass']} wrote {SANITY_PATH}", flush=True)
    return out


# ====================================================================== summarize
def _cond_rows_e5(ev, probe, cond):
    rows = ev["probes"][probe]["conditions"][cond]["rows"]
    return [{"id": rows["id"][i], "book": rows["book"][i], "correct": rows["correct"][i]}
            for i in range(len(rows["id"]))]


def _cond_acc_e5(ev, probe, cond):
    return float(ev["probes"][probe]["conditions"][cond]["summary"]["top1_acc"])


def _pair_rows_e5(rows_a, rows_b, seed=1234):
    return e2c.paired_primary_test_fast(rows_a, rows_b, field="correct", cluster_key="book",
                                        n_boot=N_BOOT, seed=seed)


def _pair_cond_e5(ev_a, ev_b, probe, cond):
    return _pair_rows_e5(_cond_rows_e5(ev_a, probe, cond), _cond_rows_e5(ev_b, probe, cond))


def _pair_within(ev, probe, cond_a, cond_b):
    return _pair_rows_e5(_cond_rows_e5(ev, probe, cond_a), _cond_rows_e5(ev, probe, cond_b))


def _holm(pvals: dict):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * float(p))
        running = max(running, val)
        adj[k] = round(running, 6)
    return adj


def _tail_ce(tr):
    hist = (tr or {}).get("history") or []
    if not hist:
        return None
    vals = [float(h.get("ce_task", 1e9)) for h in hist[-2:]]
    return float(np.mean(vals))


def _bits_rows(bits: str, books):
    out = []
    k = 0
    for bk in books:
        for j in range(Q_PER_EP):
            out.append({"id": f"{bk}_{j}", "book": bk, "correct": int(bits[k])})
            k += 1
    return out


def _curve_entry(tr, step):
    for c in (tr or {}).get("curve", []):
        if int(c.get("step", -1)) == int(step):
            return c
    return None


def _curve_rows(tr, step, probe="schema_probe"):
    ce = _curve_entry(tr, step)
    if ce is None:
        return None
    bits = ce.get(probe, {}).get("prior_bits")
    if bits is None:
        return None
    books = [f"{i:04d}" for i in range(ASSIM_EPISODES)]
    rows = _bits_rows(bits, books)
    if len(rows) * 1 != len(bits):
        return rows
    return rows


def _shortlag_rows(tr, budget):
    blocks = RETENTION_SHORTLAG_FAST if budget == "fast" else RETENTION_SHORTLAG_MID
    cs = sorted(CURVE_STEPS[budget])
    rows = []
    used = {}
    for b in blocks:
        cand = [s for s in cs if s >= b + 2 and s <= int((tr or {}).get("target_steps", 10 ** 9))]
        if not cand:
            continue
        s = cand[0]
        ce = _curve_entry(tr, s)
        if ce is None:
            continue
        r = ce.get("retention", {}).get("exact", {}).get(f"b{b:04d}")
        if r is None:
            continue
        bits = r["bits"]
        k = 0
        for slot in range(BLOCK_EPISODES):
            bk = f"b{b:04d}e{slot:02d}"
            for j in range(Q_PER_EP):
                rows.append({"id": f"{bk}_{j}", "book": bk, "correct": int(bits[k])})
                k += 1
        used[f"b{b:04d}"] = int(s)
    return rows, used


def _sup_family(pairs, floors=None):
    """pairs: list of (key, rows_a, rows_b); floors: dict key -> accuracy floor."""
    floors = floors or {}
    raw = {}
    for key, ra, rb in pairs:
        raw[key] = _pair_rows_e5(ra, rb)
    adj = _holm({k: float(v["mcnemar_exact_p"]) for k, v in raw.items()})
    out = {}
    for key, ra, rb in pairs:
        pt = dict(raw[key])
        pt["kind"] = "superiority"
        pt["p_for_holm"] = float(raw[key]["mcnemar_exact_p"])
        pt["holm_p"] = adj[key]
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        ci_t = pt["task_bootstrap_ci_pp"]
        pt["ci_lower_both_positive"] = bool(ci_cl[0] > 0 and ci_t[0] > 0)
        pt["above_floor"] = bool(pt["a_acc"] >= float(floors.get(key, 0.0)))
        pt["cleared"] = bool(pt["diff_pp"] > 0 and pt["ci_lower_both_positive"] and
                             adj[key] < 0.05 and pt["above_floor"])
        out[key] = pt
    return out


def _ni_rows_e5(rows_a, rows_b, margin_pp=NI_MARGIN_PP, n_boot=N_BOOT, seed=1234):
    pt = _pair_rows_e5(rows_a, rows_b, seed=seed)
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
    cl_pp = 100.0 * sums[pick].sum(axis=1) / np.maximum(cnts[pick].sum(axis=1), 1.0)
    p_ni = (1 + int((cl_pp <= margin_pp).sum())) / float(int(n_boot) + 1)
    rec = dict(pt)
    rec["kind"] = "non_inferiority"
    rec["margin_pp"] = float(margin_pp)
    rec["ni_cluster_bootstrap_p"] = round(float(p_ni), 6)
    rec["p_for_holm"] = round(float(p_ni), 6)
    rec["ci_lower_both_gt_margin"] = bool(
        pt["cluster_bootstrap_pooled_ci_pp"][0] > margin_pp and
        pt["task_bootstrap_ci_pp"][0] > margin_pp)
    rec["diff_ge_margin"] = bool(pt["diff_pp"] >= margin_pp)
    rec["cleared"] = False
    return rec


def _fisher_exact_p(a_ok, a_n, b_ok, b_n):
    from math import comb
    n1, n2 = int(a_n), int(b_n)
    K = int(a_ok) + int(b_ok)
    N = n1 + n2
    if N == 0:
        return 1.0
    denom = comb(N, K)

    def prob(k):
        return comb(n1, k) * comb(n2, K - k) / denom

    lo = max(0, K - n2)
    hi = min(K, n1)
    p_obs = prob(int(a_ok))
    p = 0.0
    for k in range(lo, hi + 1):
        pk = prob(k)
        if pk <= p_obs + 1e-12:
            p += pk
    return float(min(1.0, p))


def _unpaired_cluster_diff(rows_a, rows_b, seed=1235, n_boot=N_BOOT):
    def stats(rows):
        by = {}
        for r in rows:
            by.setdefault(str(r["book"]), []).append(float(r["correct"]))
        books = sorted(by)
        sums = np.array([sum(by[b]) for b in books])
        cnts = np.array([len(by[b]) for b in books])
        return books, sums, cnts
    ba, sa, ca = stats(rows_a)
    bb, sb, cb = stats(rows_b)
    acc_a = float(sa.sum() / ca.sum())
    acc_b = float(sb.sum() / cb.sum())
    rng = np.random.default_rng(int(seed))
    diffs = []
    for _ in range(int(n_boot)):
        pa = rng.integers(0, len(ba), size=len(ba))
        pb = rng.integers(0, len(bb), size=len(bb))
        da = sa[pa].sum() / max(ca[pa].sum(), 1)
        db = sb[pb].sum() / max(cb[pb].sum(), 1)
        diffs.append(100.0 * (da - db))
    diffs = np.asarray(diffs)
    ci = [round(float(np.quantile(diffs, 0.025)), 3), round(float(np.quantile(diffs, 0.975)), 3)]
    return {"a_acc": round(acc_a, 6), "b_acc": round(acc_b, 6),
            "diff_pp": round(100.0 * (acc_a - acc_b), 2), "ci_pp": ci,
            "fisher_exact_p": round(_fisher_exact_p(int(sa.sum()), int(ca.sum()),
                                                    int(sb.sum()), int(cb.sum())), 6)}


def _retention_pooled_rows(ev, nm="prior"):
    rows = []
    for key, rec in (ev.get("retention") or {}).items():
        r = rec[nm]["rows"]
        for i in range(len(r["id"])):
            rows.append({"id": r["id"][i], "book": r["book"][i], "correct": r["correct"][i]})
    return rows


def learnability_gate(evals, trains, probe, arms=None):
    arms = list(arms or NEW_ARMS)
    out = {}
    pv = float(probe["probes"]["violation_probe"]["cue_lookup_top1_acc_half_split"])
    for arm in arms:
        ev = evals.get(arm)
        tr = trains.get(arm) or {}
        if ev is None:
            out[arm] = {"learnable": False, "reason": "missing eval"}
            continue
        tail = _tail_ce(tr)
        true_s = _cond_acc_e5(ev, "schema_probe", "true")
        true_v = _cond_acc_e5(ev, "violation_probe", "true")
        mask_v = _cond_acc_e5(ev, "violation_probe", "mask_key")
        shuf_v = _cond_acc_e5(ev, "violation_probe", "shuffled_memory")
        nw_v = _cond_acc_e5(ev, "violation_probe", "no_write")
        pt_mask = _pair_within(ev, "violation_probe", "true", "mask_key")
        crit_i = bool(true_s >= 0.40 or (tail is not None and tail <= 1.60))
        crit_ii = bool(true_v > mask_v and float(pt_mask["mcnemar_exact_p"]) < 0.05 and
                       mask_v <= 0.25)
        crit_iii = bool(shuf_v <= 0.25 and nw_v <= 0.25)
        crit_iv = bool(pv <= 0.20)
        finite = bool(tr.get("completed", False) and
                      all(math.isfinite(float(h.get("ce_task", 1.0)))
                          for h in (tr.get("history") or [])))
        rec = {"tail_ce": None if tail is None else round(tail, 4),
               "true_schema": round(true_s, 6), "true_violation": round(true_v, 6),
               "mask_violation": round(mask_v, 6), "shuffled_violation": round(shuf_v, 6),
               "no_write_violation": round(nw_v, 6),
               "true_vs_mask_p": float(pt_mask["mcnemar_exact_p"]),
               "crit_i": crit_i, "crit_ii": crit_ii, "crit_iii": crit_iii,
               "crit_iv_probe_violation_lookup_le_20": crit_iv,
               "finite_and_completed": finite,
               "learnable": bool(crit_i and crit_ii and crit_iii and crit_iv and finite)}
        out[arm] = rec
    return out


def retention_guard(ev, arm):
    true_s = _cond_acc_e5(ev, "schema_probe", "true")
    fast_s = _cond_acc_e5(ev, "schema_probe", "fast_only")
    slow_cap = _cond_acc_e5(ev, "schema_probe", "slow_only")
    slow_prior = _cond_acc_e5(ev, "schema_probe", "slow_only_prior")
    pt_tf = _pair_within(ev, "schema_probe", "true", "fast_only")
    harm = bool(true_s < fast_s - 1e-12 and float(pt_tf["mcnemar_exact_p"]) < 0.05)
    true_v = _cond_acc_e5(ev, "violation_probe", "true")
    mask_v = _cond_acc_e5(ev, "violation_probe", "mask_key")
    nw_v = _cond_acc_e5(ev, "violation_probe", "no_write")
    shuf_v = _cond_acc_e5(ev, "violation_probe", "shuffled_memory")
    rw_v = _cond_acc_e5(ev, "violation_probe", "random_write")
    wrong_v = _cond_acc_e5(ev, "violation_probe", "wrong_value")
    prior_v = _cond_acc_e5(ev, "violation_probe", "slow_only_prior")
    pt_shuf = _pair_within(ev, "violation_probe", "true", "shuffled_memory")
    pt_nw = _pair_within(ev, "violation_probe", "true", "no_write")
    controls_ok = bool(mask_v <= 0.25 and nw_v <= 0.25 and shuf_v <= 0.25 and rw_v <= 0.25)
    memory_ok = bool(true_v > shuf_v and float(pt_shuf["mcnemar_exact_p"]) < 0.05 and
                     true_v > nw_v and float(pt_nw["mcnemar_exact_p"]) < 0.05)
    schema_specific_ok = bool(prior_v <= 0.25)
    healthy = bool((not harm) and controls_ok and memory_ok and schema_specific_ok)
    return {"arm": arm, "true_schema": round(true_s, 6), "fast_only_schema": round(fast_s, 6),
            "slow_only_schema": round(slow_cap, 6), "slow_only_prior_schema": round(slow_prior, 6),
            "true_vs_fast_only_p": float(pt_tf["mcnemar_exact_p"]), "harm_vs_fast_only": harm,
            "violation_controls": {"true": round(true_v, 6), "mask_key": round(mask_v, 6),
                                   "no_write": round(nw_v, 6), "shuffled_memory": round(shuf_v, 6),
                                   "random_write": round(rw_v, 6),
                                   "wrong_value": round(wrong_v, 6),
                                   "slow_only_prior": round(prior_v, 6)},
            "controls_at_chance": controls_ok, "memory_dependence_ok": memory_ok,
            "schema_specificity_prior_le_25": schema_specific_ok, "healthy": healthy}


def _load_arm_eval(budget, arm):
    p = evals_dir(budget) / f"eval_{arm}.json"
    return _read_json(p) if p.exists() else None


def _load_arm_train(budget, arm):
    p = train_dir(budget, arm) / "train.json"
    if not p.exists():
        p = train_dir(budget, arm) / "run_meta.json"
        return None
    return _read_json(p)


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    ART.mkdir(parents=True, exist_ok=True)
    evals = {}
    for arm in NEW_ARMS:
        ev = _load_arm_eval(budget, arm)
        if ev is None:
            raise FileNotFoundError(f"missing eval for {arm} at budget {budget}; run eval first")
        evals[arm] = ev
    trains = {arm: _load_arm_train(budget, arm) for arm in NEW_ARMS}
    probe = _read_json(PROBE_PATH) if PROBE_PATH.exists() else compute_probe()
    gate = learnability_gate(evals, trains, probe)
    gate_passed = any(g.get("learnable") for g in gate.values())
    # ---- family S (schema acceleration; PRIMARY vs schema control)
    floors_s = {"S1": INFORMATIVE_FLOOR, "S2": INFORMATIVE_FLOOR}
    pairs_s = []
    s_records = {}
    rows_s1_a = _cond_rows_e5(evals[PRIMARY], "schema_probe", "slow_only_prior")
    rows_s1_b = _cond_rows_e5(evals[SCHEMA_CONTROL], "schema_probe", "slow_only_prior")
    pairs_s.append(("S1", rows_s1_a, rows_s1_b))
    early = int(EARLY_STEP[budget])
    rows_s2_a = _curve_rows(trains.get(PRIMARY), early, "schema_probe")
    rows_s2_b = _curve_rows(trains.get(SCHEMA_CONTROL), early, "schema_probe")
    s2_available = bool(rows_s2_a and rows_s2_b)
    if s2_available:
        pairs_s.append(("S2", rows_s2_a, rows_s2_b))
    fam_s = _sup_family(pairs_s, floors=floors_s)
    fam_s["S1"]["comparison"] = f"{PRIMARY} vs {SCHEMA_CONTROL} schema_probe slow_only_prior"
    fam_s["S1"]["label"] = "S1 schema transfer (steady state)"
    if s2_available:
        fam_s["S2"]["comparison"] = (f"{PRIMARY} vs {SCHEMA_CONTROL} schema_probe[:{ASSIM_EPISODES}] "
                                     f"slow_only_prior at early step {early}")
        fam_s["S2"]["label"] = "S2 assimilation speed (early checkpoint)"
        fam_s["S2"]["early_step"] = early
    else:
        fam_s["S2"] = {"label": "S2 assimilation speed (early checkpoint)", "early_step": early,
                       "cleared": False, "error": "curve rows missing (train.json has no curve)",
                       "n": 0, "diff_pp": 0.0, "mcnemar_exact_p": 1.0, "holm_p": 1.0,
                       "a_acc": 0.0, "b_acc": 0.0,
                       "cluster_bootstrap_pooled_ci_pp": [0.0, 0.0],
                       "task_bootstrap_ci_pp": [0.0, 0.0], "above_floor": False}
    # descriptive S-family for the uniform arm (same pre-registered comparison, not confirmatory)
    fam_s_uniform = {}
    ra = _cond_rows_e5(evals[UNIFORM_ARM], "schema_probe", "slow_only_prior")
    ft = _pair_rows_e5(ra, rows_s1_b)
    c_cl = ft["cluster_bootstrap_pooled_ci_pp"]
    c_t = ft["task_bootstrap_ci_pp"]
    fam_s_uniform["S1"] = {**ft, "kind": "superiority",
                           "above_floor": bool(ft["a_acc"] >= INFORMATIVE_FLOOR),
                           "ci_lower_both_positive": bool(c_cl[0] > 0 and c_t[0] > 0)}
    fam_s_uniform["S1"]["descriptive_cleared"] = bool(
        ft["diff_pp"] > 0 and fam_s_uniform["S1"]["ci_lower_both_positive"] and
        float(ft["mcnemar_exact_p"]) < 0.05 and fam_s_uniform["S1"]["above_floor"])
    # ---- family R (sleep replay & retention; PRIMARY vs replay-off)
    sh_a, used_a = _shortlag_rows(trains.get(PRIMARY), budget)
    sh_b, used_b = _shortlag_rows(trains.get(REPLAY_OFF_ARM), budget)
    r1_available = bool(len(sh_a) > 0 and len(sh_b) > 0)
    r2_a = _cond_rows_e5(evals[PRIMARY], "schema_probe", "slow_only_prior")
    r2_b = _cond_rows_e5(evals[REPLAY_OFF_ARM], "schema_probe", "slow_only_prior")
    fam_r = {}
    if r1_available:
        r1 = _pair_rows_e5(sh_a, sh_b)
        fam_r["R1"] = {**r1, "kind": "superiority",
                       "label": "R1 short-lag old-episode retention (sleep replay vs off)",
                       "blocks_primary": used_a, "blocks_off": used_b,
                       "above_floor": bool(r1["a_acc"] >= INFORMATIVE_FLOOR)}
    else:
        fam_r["R1"] = {"label": "R1 short-lag old-episode retention (sleep replay vs off)",
                       "error": "no short-lag retention rows", "cleared": False, "n": 0,
                       "diff_pp": 0.0, "mcnemar_exact_p": 1.0, "a_acc": 0.0, "b_acc": 0.0,
                       "cluster_bootstrap_pooled_ci_pp": [0.0, 0.0],
                       "task_bootstrap_ci_pp": [0.0, 0.0], "above_floor": False}
    r2 = _ni_rows_e5(r2_a, r2_b)
    r2["label"] = f"R2 sleep non-harm: schema_probe slow_only_prior non-inferior to {REPLAY_OFF_ARM}"
    fam_r["R2"] = r2
    p_for_holm_r = {"R1": float(fam_r["R1"].get("mcnemar_exact_p", 1.0)),
                    "R2": float(fam_r["R2"].get("p_for_holm", 1.0))}
    adj_r = _holm(p_for_holm_r)
    fam_r["R1"]["holm_p"] = adj_r["R1"]
    fam_r["R1"]["p_for_holm"] = p_for_holm_r["R1"]
    fam_r["R1"]["cleared"] = bool(
        fam_r["R1"]["diff_pp"] > 0 and
        fam_r["R1"].get("cluster_bootstrap_pooled_ci_pp", [0, 0])[0] > 0 and
        fam_r["R1"].get("task_bootstrap_ci_pp", [0, 0])[0] > 0 and
        adj_r["R1"] < 0.05 and fam_r["R1"]["above_floor"])
    fam_r["R2"]["holm_p"] = adj_r["R2"]
    fam_r["R2"]["cleared"] = bool(fam_r["R2"].get("diff_ge_margin") and
                                  fam_r["R2"].get("ci_lower_both_gt_margin") and
                                  adj_r["R2"] < 0.05)
    # descriptive R for uniform arm
    sh_u, _ = _shortlag_rows(trains.get(UNIFORM_ARM), budget)
    desc_r_uniform = {}
    if sh_u:
        pt = _pair_rows_e5(sh_u, sh_b)
        desc_r_uniform["shortlag_vs_off"] = {**pt, "diff_vs_off_pp": pt["diff_pp"]}
    # ---- retention guards
    guards = {arm: retention_guard(evals[arm], arm) for arm in NEW_ARMS}
    # ---- schema effect on retention (consistent vs inconsistent, own maps -> unpaired)
    ret_cons = _retention_pooled_rows(evals[PRIMARY], "prior")
    ret_incons = _retention_pooled_rows(evals[SCHEMA_CONTROL], "prior")
    ret_effect = _unpaired_cluster_diff(ret_cons, ret_incons) if (ret_cons and ret_incons) else None
    # ---- condition tables
    conds = {}
    for probe_name in ALLOWED_PROBES:
        conds[probe_name] = {}
        for arm in NEW_ARMS:
            ev = evals[arm]
            row = {}
            for cname in ("true", "wrong_value", "noisy_key", "mask_key", "shuffled_memory",
                          "random_write", "no_write", "slow_only", "slow_only_prior", "fast_only",
                          "gateoff", "slow_only_matched", "capture_off"):
                try:
                    row[cname] = round(_cond_acc_e5(ev, probe_name, cname), 6)
                except KeyError:
                    row[cname] = None
            conds[probe_name][arm] = row
    # ---- retention final table (prior / capture) per arm
    ret_table = {}
    for arm in NEW_ARMS:
        ev = evals[arm]
        ret_table[arm] = {}
        for key in sorted((ev.get("retention") or {}).keys()):
            ret_table[arm][key] = {
                "prior": round(float(ev["retention"][key]["prior"]["summary"]["top1_acc"]), 6),
                "capture": round(float(ev["retention"][key]["capture"]["summary"]["top1_acc"]), 6)}
    # ---- policy sweep table (per arm; same fast model, all 10 policy stores)
    policy_sweep = {"schema_probe": {}, "violation_probe": {}, "retention_mean": {}}
    policy_sweep_by_arm = {}
    for arm in NEW_ARMS:
        sw = (evals[arm].get("policy_sweep") or {})
        d = {"schema_probe": {}, "violation_probe": {}, "retention_mean": {}}
        for pr in ALLOWED_PROBES:
            for pol in POLICIES:
                if pr in sw and pol in sw[pr]:
                    d[pr][pol] = sw[pr][pol]
        if "retention" in sw and sw["retention"]:
            for pol in POLICIES:
                vals = [sw["retention"][b][pol]["prior"] for b in sw["retention"]
                        if pol in sw["retention"][b]]
                caps = [sw["retention"][b][pol]["capture"] for b in sw["retention"]
                        if pol in sw["retention"][b]]
                if vals:
                    d["retention_mean"][pol] = {
                        "prior": round(float(np.mean(vals)), 6),
                        "capture": round(float(np.mean(caps)), 6), "n_blocks": len(vals)}
        policy_sweep_by_arm[arm] = d
    policy_sweep = policy_sweep_by_arm[PRIMARY]
    # ---- curves
    curves = {}
    for arm in NEW_ARMS:
        tr = trains.get(arm) or {}
        curves[arm] = []
        for ce in tr.get("curve", []):
            curves[arm].append({
                "step": int(ce.get("step", -1)), "episodes": int(ce.get("episodes", -1)),
                "schema_slow_only_prior": ce.get("schema_probe", {}).get("slow_only_prior"),
                "schema_fast_only": ce.get("schema_probe", {}).get("fast_only"),
                "schema_true": ce.get("schema_probe", {}).get("true"),
                "violation_slow_only_prior": ce.get("violation_probe", {}).get("slow_only_prior"),
                "retention_exact": {k: v["acc"] for k, v in
                                    (ce.get("retention", {}).get("exact") or {}).items()},
            })
    # ---- reading
    if budget == FAST:
        reading = "LEARNABLE_RUN_MID" if gate_passed else "TASK_NOT_LEARNED_AT_FAST"
    else:
        s1_ok = bool(fam_s["S1"].get("cleared"))
        s2_ok = bool(fam_s.get("S2", {}).get("cleared"))
        r1_ok = bool(fam_r["R1"].get("cleared"))
        r2_ok = bool(fam_r["R2"].get("cleared"))
        guard_ok = bool(guards[PRIMARY]["healthy"])
        if not gate_passed:
            reading = "TASK_NOT_LEARNED_AT_MID"
        elif not (s1_ok and s2_ok):
            if s1_ok and not s2_ok:
                reading = "SCHEMA_STEADY_STATE_ONLY_NO_SPEEDUP"
            elif s2_ok and not s1_ok:
                reading = "SCHEMA_EARLY_ONLY_FADED"
            else:
                reading = "NO_SCHEMA_ACCELERATION"
        elif not r2_ok:
            reading = "REPLAY_OR_HOMEOSTASIS_HARM"
        elif not guard_ok:
            reading = "CROSS_EPISODE_SCHEMA_SUPPORTED_GUARD_UNHEALTHY"
        elif r1_ok:
            reading = "CROSS_EPISODE_CONSOLIDATION_AND_REPLAY_SUPPORTED"
        else:
            reading = "CROSS_EPISODE_SCHEMA_SUPPORTED_REPLAY_NEUTRAL"
    res = {
        "schema": "plastic_8k_2l_e5_results_v1", "created_utc": _now_utc(), "card_e5": CARD,
        "budget": budget, "evidence_label": EVIDENCE_LABEL[budget],
        "arm_roles": {"primary": PRIMARY, "schema_control": SCHEMA_CONTROL,
                      "uniform_replay_control": UNIFORM_ARM, "replay_off_control": REPLAY_OFF_ARM},
        "reading": reading, "gate_passed": bool(gate_passed),
        "learnability_gate": gate,
        "family_S_schema": fam_s, "family_S_uniform_descriptive": fam_s_uniform,
        "family_R_sleep": fam_r, "retention_uniform_descriptive": desc_r_uniform,
        "retention_guard": guards, "retention_schema_effect_unpaired": ret_effect,
        "conditions": conds, "retention_final": ret_table,
        "policy_sweep": policy_sweep, "policy_sweep_by_arm": policy_sweep_by_arm,
        "curves": curves,
        "probe": probe,
        "config": {"primary_endpoint": {"holm_m": HOLM_M, "comparisons":
                                        [[a, b, c] for a, b, c, _p, _l in PRIMARY_COMPARISONS]},
                   "retention_family": {"holm_m": HOLM_M, "comparisons":
                                        [[a, b, c] for a, b, c, _l in RETENTION_COMPARISONS],
                                        "non_inferiority_margin_pp": NI_MARGIN_PP},
                   "early_step": EARLY_STEP[budget], "curve_steps": list(CURVE_STEPS[budget]),
                   "schema_spec": schema_spec(), "sleep_spec": sleep_spec(),
                   "sleep_constants": {"ep_decay": EP_DECAY, "sleep_decay": SLEEP_DECAY,
                                       "r_replay": R_REPLAY, "replay_eta": REPLAY_ETA,
                                       "buf_cap": BUF_CAP}},
        "params": {arm: analytic_param_breakdown(arm)["total"] for arm in NEW_ARMS},
        "flops_per_token": {arm: flops_per_token(arm)["total"] for arm in NEW_ARMS},
    }
    jp, mp = results_paths(budget)
    jp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    mp.write_text(_render_md_e5(res, evals, trains), encoding="utf-8")
    print(f"[p8-2l-e5-summarize] budget={budget} reading={reading} gate={gate_passed} "
          f"S1={fam_s['S1'].get('cleared')} S2={fam_s.get('S2', {}).get('cleared')} "
          f"R1={fam_r['R1'].get('cleared')} R2={fam_r['R2'].get('cleared')} "
          f"guard={guards[PRIMARY]['healthy']} wrote {jp} + {mp}", flush=True)
    return res


def _render_md_e5(res, evals, trains):
    L = []
    A = L.append
    A(f"# E5 cross-episode systems consolidation + sleep replay/homeostasis + schema"
      f" — budget `{res['budget']}` (card t_16687479)\n")
    A(f"_created {res['created_utc']} - single seed 20261224 - 2L/8k skeleton - "
      f"local only (fast); exploratory mid via rental bundle_\n")
    A(f"**Evidence class:** {res['evidence_label']}\n")
    A("## Verdict\n")
    A(f"- budget verdict: **{res['budget']}**")
    A(f"- reading: **{res['reading']}**")
    A(f"- learnability gate: **{'PASSED' if res['gate_passed'] else 'FAILED'}**"
      f" (new arms: {', '.join(a for a, g in res['learnability_gate'].items() if g.get('learnable'))})")
    for arm, g in res["retention_guard"].items():
        A(f"- retention guard [{arm}]: **{g['healthy']}** (true={g['true_schema']}, "
          f"fast_only={g['fast_only_schema']}, slow_only_prior={g['slow_only_prior_schema']}, "
          f"viol controls {g['violation_controls']})")
    A("")
    A("## Arms and mechanism (0 new parameters; persistent rank-16 slow store)\n")
    A("| arm | role | policy | stream | sleep replay | sleep downscale | params | FLOPs/tok |")
    A("|---|---|---|---|---|---|---|---|")
    roles = {PRIMARY: "PRIMARY", SCHEMA_CONTROL: "schema control", UNIFORM_ARM: "uniform replay control",
             REPLAY_OFF_ARM: "sleep ablation (off)"}
    for arm in NEW_ARMS:
        v = ARM_ENGRAM[arm]
        A(f"| {arm} | {roles[arm]} | {v['policy']} | {v['stream']} | "
          f"{POLICY_REPLAY[v['policy']]} | {POLICY_DOWNSCALE[v['policy']]} | "
          f"{res['params'][arm]} | {res['flops_per_token'][arm]} |")
    A("")
    A("- persistent slow store: `S <- EP_DECAY * S + eta_capture * tau_now` per episode "
      f"(EP_DECAY={EP_DECAY:.6f}), sequential stream order; never reset per episode; sleep every "
      f"{BLOCK_EPISODES} episodes: `S <- {SLEEP_DECAY} * S` then R={R_REPLAY} replay entries by "
      f"deterministic Gumbel-top-k weighted sampling (REPLAY_ETA={REPLAY_ETA}).")
    A("- schema: consistent = fixed bijection key->value `SCHEMA_PERM`; inconsistent = fresh uniform "
      "random bijection per episode (matched keys/query order/cue noise); 8 pairs, 8 values, "
      "chance 12.5%.")
    A("")
    A("## Condition table — schema_probe (consistent dev, 512 episodes, 4,096 rows; chance 12.5%)\n")
    cols = ("true", "wrong_value", "noisy_key", "mask_key", "shuffled_memory", "random_write",
            "no_write", "slow_only", "slow_only_prior", "fast_only", "gateoff", "capture_off")
    A("| arm | " + " | ".join(cols) + " |")
    A("|---|" + "---|" * len(cols))
    for arm in NEW_ARMS:
        row = res["conditions"]["schema_probe"][arm]
        A(f"| {arm} | " + " | ".join(
            "-" if row.get(c) is None else f"{100*row[c]:.2f}%" for c in cols) + " |")
    A("")
    A("## Condition table — violation_probe (inconsistent dev, 512 episodes, 4,096 rows; chance 12.5%)\n")
    A("| arm | " + " | ".join(cols) + " |")
    A("|---|" + "---|" * len(cols))
    for arm in NEW_ARMS:
        row = res["conditions"]["violation_probe"][arm]
        A(f"| {arm} | " + " | ".join(
            "-" if row.get(c) is None else f"{100*row[c]:.2f}%" for c in cols) + " |")
    A("")
    A("## Family S — schema acceleration (Holm m=2; PRIMARY vs e5-cross-inconsistent; "
      "superiority, >=25% floor)\n")
    A("| key | condition | n | A | B | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | "
      "cleared | above floor |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in ("S1", "S2"):
        r = res["family_S_schema"].get(key)
        if not r:
            continue
        A(f"| {key} | {r.get('label')} | {r.get('n', 0)} | {100*r.get('a_acc', 0):.2f}% | "
          f"{100*r.get('b_acc', 0):.2f}% | {r.get('diff_pp', 0):+.2f} | "
          f"{r.get('cluster_bootstrap_pooled_ci_pp')} | {r.get('task_bootstrap_ci_pp')} | "
          f"{r.get('mcnemar_exact_p')} | {r.get('holm_p')} | **{r.get('cleared')}** | "
          f"{r.get('above_floor')} |")
    A("")
    A("## Family R — sleep replay & retention (Holm m=2; PRIMARY vs e5-replay-off)\n")
    A("| key | condition | n | A | B | diff pp | cluster CI pp | task CI pp | p (McNemar / NI) | "
      "Holm p | cleared |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for key in ("R1", "R2"):
        r = res["family_R_sleep"].get(key, {})
        pv = r.get("mcnemar_exact_p") if key == "R1" else r.get("ni_cluster_bootstrap_p")
        A(f"| {key} | {r.get('label')} | {r.get('n', 0)} | {100*r.get('a_acc', 0):.2f}% | "
          f"{100*r.get('b_acc', 0):.2f}% | {r.get('diff_pp', 0):+.2f} | "
          f"{r.get('cluster_bootstrap_pooled_ci_pp')} | {r.get('task_bootstrap_ci_pp')} | {pv} | "
          f"{r.get('holm_p')} | **{r.get('cleared')}** |")
    A("")
    A("## Learnability gate (pre-registered)\n")
    A("| arm | tail CE | true schema | true violation | mask viol | shuffled viol | no_write viol | "
      "crit i | crit ii | crit iii | crit iv | learnable |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, g in res["learnability_gate"].items():
        A(f"| {arm} | {g.get('tail_ce')} | {g.get('true_schema')} | {g.get('true_violation')} | "
          f"{g.get('mask_violation')} | {g.get('shuffled_violation')} | "
          f"{g.get('no_write_violation')} | {g.get('crit_i')} | {g.get('crit_ii')} | "
          f"{g.get('crit_iii')} | {g.get('crit_iv_probe_violation_lookup_le_20')} | "
          f"**{g.get('learnable')}** |")
    A("")
    A("- probe: violation lookup "
      f"{res['probe']['probes']['violation_probe']['cue_lookup_top1_acc_half_split']} "
      "(chance), schema lookup "
      f"{res['probe']['probes']['schema_probe']['cue_lookup_top1_acc_half_split']} (construct).")
    A("")
    A("## Assimilation curves (exact active-store `slow_only_prior`, 128-episode probe)\n")
    A("| arm | step | episodes | schema prior | schema fast_only | schema true | violation prior |")
    A("|---|---|---|---|---|---|---|")
    for arm in NEW_ARMS:
        for c in res["curves"][arm]:
            A(f"| {arm} | {c['step']} | {c['episodes']} | {c['schema_slow_only_prior']} | "
              f"{c['schema_fast_only']} | {c['schema_true']} | {c['violation_slow_only_prior']} |")
    A("")
    A("## Retention (exact active-store `slow_only_prior` / `slow_only` capture, final ckpt)\n")
    A("| arm | block | prior | capture |")
    A("|---|---|---|---|")
    for arm in NEW_ARMS:
        for key, v in res["retention_final"][arm].items():
            A(f"| {arm} | {key} | {100*v['prior']:.2f}% | {100*v['capture']:.2f}% |")
    A("")
    A("## Within-simulator replay-policy sweep (value-code readout accuracy, equal budget R=16; "
      "prior = store only, capture = prior + episode capture)\n")
    sw_by = res.get("policy_sweep_by_arm") or {PRIMARY: res.get("policy_sweep", {})}
    for arm_sw in (PRIMARY, SCHEMA_CONTROL):
        d = sw_by.get(arm_sw)
        if not d:
            continue
        A(f"### arm `{arm_sw}` (stream `{ARM_ENGRAM[arm_sw]['stream']}`)\n")
        A("| policy | schema prior | schema capture | violation prior | violation capture | "
          "retention mean prior | retention mean capture |")
        A("|---|---|---|---|---|---|---|")
        for pol in POLICIES:
            s = d["schema_probe"].get(pol, {})
            v = d["violation_probe"].get(pol, {})
            rm = d["retention_mean"].get(pol, {})
            A(f"| {pol} | {s.get('prior')} | {s.get('capture')} | {v.get('prior')} | "
              f"{v.get('capture')} | {rm.get('prior')} | {rm.get('capture')} |")
        A("")
    A("")
    if res.get("retention_schema_effect_unpaired"):
        re = res["retention_schema_effect_unpaired"]
        A("## Schema effect on old-episode retention (consistent vs inconsistent, unpaired probes)\n")
        A(f"- pooled retention prior: consistent {100*re['a_acc']:.2f}% vs inconsistent "
          f"{100*re['b_acc']:.2f}%; diff {re['diff_pp']:+.2f} pp (cluster bootstrap CI "
          f"{re['ci_pp']}); Fisher exact p {re['fisher_exact_p']} (descriptive; probes have "
          "different golds so McNemar is not applicable).")
        A("")
    if res["family_S_uniform_descriptive"].get("S1"):
        u = res["family_S_uniform_descriptive"]["S1"]
        A(f"- descriptive uniform-replay S1 (vs inconsistent): diff {u['diff_pp']:+.2f} pp, "
          f"p {u['mcnemar_exact_p']}, cleared {u['descriptive_cleared']}")
    A("")
    A("## Notes\n")
    A("- The slow term sends zero CE gradient into every parameter, so arms on the same stream "
      "have bitwise identical fast/backbone parameters; only the persistent slow store differs.")
    A("- `slow_only_prior` = persistent prior store readout with fast readout off and NO episode "
      "capture; `slow_only` = prior store + the episode's own boundary capture; `fast_only` = slow "
      "off; `capture_off` = w2 zero (equals fast_only).")
    A("- `schema_probe` at a checkpoint/eval uses the mapping of the most recent completed "
      "training block (block = step − 1); in v2 the schema is block-scoped and fresh per block "
      "(few birthday collisions per 512 blocks), so `no_write`/`shuffled_memory` are memory "
      "controls on both probe families.")
    A("- Protocol revision v2 (pre-registered before any v2 run): the v1 fast pilot used one fixed "
      "schema across the whole stream; the backbone memorized it (`fast_only` 100%, "
      "`violation_probe` true 12.5%), confounding the schema endpoints; v2 scopes the schema to "
      "blocks. v1 fast numbers are archived as a pilot diagnostic only.")
    A("- Within-simulator sweep metric is value-code readout accuracy (diagnostic; gate amplitude "
      "cancels in the argmax); endpoints use exact model conditions.")
    A("- No text data is used; frozen v1/v2 task files are never opened; parents E3/E3b/E3c/E3d, "
      "frozen suites and checkpoints are read-only.")
    A("")
    return "\n".join(L) + "\n"


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description="E5 cross-episode systems consolidation + sleep replay + schema")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("snapshot-mid")
    sub.add_parser("refs")
    sub.add_parser("audit")
    sub.add_parser("probe")
    sub.add_parser("layout")
    sub.add_parser("gradprobe")
    sub.add_parser("sanity")
    sub.add_parser("dump-config")
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True)
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--tiny", action="store_true")
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True)
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--device", default=None)
    p.add_argument("--plug", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--n-eval", type=int, default=0)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("summarize")
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p = sub.add_parser("smoke")
    p.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "eval":
        eval_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)
    elif args.cmd == "refs":
        refs_cmd(args)
    elif args.cmd == "probe":
        probe_cmd(args)
    elif args.cmd == "audit":
        audit_cmd(args)
    elif args.cmd == "gradprobe":
        gradprobe_cmd(args)
    elif args.cmd == "sanity":
        sanity_cmd(args)
    elif args.cmd == "smoke":
        smoke_cmd(args)
    elif args.cmd == "snapshot-mid":
        snapshot_mid_cmd(args)
    elif args.cmd == "layout":
        layout_cmd(args)
    elif args.cmd == "dump-config":
        dump_config_cmd(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()



