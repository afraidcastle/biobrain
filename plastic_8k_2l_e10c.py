"""plastic_8k_2l_e10c.py — E10c: INDEPENDENT-SEED REPLICATION (seed 20261225) of the
E10b selective, position-safe attention-read memory-token interface on 2L/8k language
(card t_1609c630; E10b parent card t_93285871, commit 4d55f31).

E10b (seed 20261224, full 140M-token arms) read SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE
(single-seed PILOT_POSITIVE_PENDING_REPLICATION): e10b-cond-mem early-fact test top-1
0.9983 vs shuffled 0.3283 / param-plain 0.3583 / plain 0.3533 / note 0.4750 (F-A..F-E
cleared), standard plain-path lm_block BPB 1.56588 vs E10 plain 1.56778 (NI), cloze_mc
67.82% vs 67.24%, recall_near 16.09% vs 17.24% (ns), recall_far 18/232 tie, @memoff
parity exact, forced-memory stress +0.272 BPB (safe only when query-gated), and
e10b-posfix still harmed cloze_mc (48.85%).

E10c is the pre-registered independent-seed replication: the SAME 4 arms, architecture,
objective, data order rules, budget (34,179 steps x 4,096 = 139,997,184 tokens/arm),
frozen E10 plan/suites + frozen 8k ruler v1, pre-registered endpoints/statistics and
reading conditions, at seed 20261225 (not 20261224).  ONLY the seed changes:
  - SEED = 20261225 drives model initialization (p8.seed_all before construction) and
    the deterministic e10b-dropout mask RNG numpy default_rng([SEED, step]);
  - DATA_SEED stays 20261224 (frozen windows/plan/data order bitwise unchanged).
E10b parent files/artifacts are READ-ONLY and hash-pinned (bitwise untouched check);
E10c init at seed 20261224 == E10b init bitwise; E10c init at 20261225 differs.

Interface (unchanged from E10b; isolated add-on; E10b/E10/E8/E8b parents read-only;
frozen assets untouched; no 6L/8k port):
  1. POSITION FIX (all 4 arms): dedicated learned mem_pos [K=8, d=384] (+3,072 params);
     query tokens keep exact plain positions x_q[t] = tok_emb(q_t) + pos_emb[t].
  2. SELECTIVE ROUTING (primary e10b-cond-mem): memory only on the early-fact query
     path; NTP + standard ruler eval run the TRAINED plain LM path.

Arms (arm names identical to E10b; 4 arms, identical data/order/steps/objective;
loss = CE_ntp + 0.01*CE_fact):
  e10b-cond-mem            PRIMARY  conditional: NTP plain, ruler std plain, fact path memory
  e10b-cond-mem-shuffled   CONTROL  identical but memory written from another example
  e10b-dropout             CONTROL  memory on every NTP window + 50% per-window null
                                    memory dropout (dedicated positions), always-on at eval
  e10b-posfix              CONTROL  E10 always-on memory with dedicated positions only
                                    (no dropout, no routing) -> isolates duplicate positions
Read-only references (never modified): E10b full/fast results + artifacts (replication
parent, descriptive comparison only), E10 e10-plain / e10-param-plain / E8 e8-p0-obj001
(verdict comparators), frozen early-fact plan/suites + frozen 8k ruler v1
(sha 013f9f75...).  The plain code path is code-identical to E10's plain arm and the
plain NTP CE == e10.e10_step_loss kind='plain' CE bitwise on the same weights.

Subcommands
  layout        analytic param / FLOPs table
  sanity        tiny CPU checks (taskbed reused from E10, position fix, routing, dropout)
  leakage       16-token shingle audit of the frozen E10 plan/suite streams -> leakage_e10c.json
  audit         full pre-registered audit -> runs/plastic_8k_2l_e10c/audit_2l_e10c.json
  snapshot-full isolated full-budget snapshot (must exist before any full training)
  smoke         4-step GPU smoke per arm (step time / VRAM / full-run wall estimate)
  train         --arm <arm> --budget fast|full [--resume] [--max-seconds S]
  val           --arm <arm> --budget ...
  eval          --arm <arm> --budget ... [--plug memoff|forced_mem]
  eval-fact     --arm <arm> --budget ... (early-fact suites: memory/learned/memoff/shuffled_eval)
  summarize     --budget fast|full -> plastic_8k_2l_e10c_results_<budget>.{json,md}
  dump-config   write configs/plastic_8k_2l_e10c.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402  read-only parent (frozen 8k ruler, stream, helpers)
import plastic_8k_2l as m2  # noqa: E402  read-only parent (2L/8k skeleton + harness)
import plastic_8k_2l_e10 as e10  # noqa: E402  read-only parent (E10 protocol/plan/suites)
import stats_conventions as sc  # noqa: E402
from memory_tokens import MemoryTokenBank  # noqa: E402  read-only parent (frozen bank)

# --------------------------------------------------------------------- identity / paths
CARD = "t_1609c630"
PARENT_E10B_CARD = "t_93285871"
PARENT_E10_CARD = "t_5651a6d6"
PARENT_E8_CARD = "t_9baf70e6"
PARENT_E8B_CARD = "t_25452719"
PARENT_2L_CARD = m2.CARD_2L
PROTOCOL = "plastic_8k_2l_e10c_protocol.md"
MODULE = "plastic_8k_2l_e10c.py"

ART = ROOT / "runs" / "plastic_8k_2l_e10c"
FAST_DIR = ART / "fast"
FULL_DIR = ART / "full"
FULL_SNAP_DIR = ART / "full_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e10c.json"
LEAK_PATH = ART / "leakage_e10c.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e10c.json"

# read-only E10b PARENT (replication source; never modified; hash-pinned)
E10B_FULL_RESULTS = ROOT / "plastic_8k_2l_e10b_results_full.json"
E10B_FULL_MD = ROOT / "plastic_8k_2l_e10b_results_full.md"
E10B_FAST_RESULTS = ROOT / "plastic_8k_2l_e10b_results_fast.json"
E10B_FAST_MD = ROOT / "plastic_8k_2l_e10b_results_fast.md"
E10B_MODULE = ROOT / "plastic_8k_2l_e10b.py"
E10B_PROTOCOL = ROOT / "plastic_8k_2l_e10b_protocol.md"
E10B_READING = "SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE"
E10B_PRIMARY_TEST_TOP1 = 0.9983
E10B_PRIMARY_LM_BLOCK_BPB = 1.56588
E10B_PARENT_ARTIFACT_KEYS = (
    "plastic_8k_2l_e10b.py", "plastic_8k_2l_e10b_protocol.md",
    "configs/plastic_8k_2l_e10b.json",
    "plastic_8k_2l_e10b_results_fast.json", "plastic_8k_2l_e10b_results_fast.md",
    "plastic_8k_2l_e10b_results_full.json", "plastic_8k_2l_e10b_results_full.md",
    "tests/test_plastic_8k_2l_e10b.py",
    "local_plastic_8k_2l_e10b_run.sh", "rental_e10b_run.sh", "build_e10b_rental_bundle.sh",
    "runs/plastic_8k_2l_e10b/leakage_e10b.json", "runs/plastic_8k_2l_e10b/audit_2l_e10b.json",
    "runs/plastic_8k_2l_e10b/sanity.json",
)
# seed-verification digests (sha256 over sorted state_dict tensors: backbone + bank + mem_pos)
E10B_INIT_DIGEST_20261224 = "3cda1169ed179276f96c02b15429ce5a4277d82cb6e502e6af8c854295c79b7b"
E10C_INIT_DIGEST_20261225 = "8a46c643dd9496904d254f2e1945d852c02b679831fe5c792b0cac80c1401f06"
M2_PLAIN_INIT_DIGEST_20261224 = "80c111ea4dd73d1e5193ef5d59e4e44312ca917da36f2ca11059255fa15ff6a2"
M2_PLAIN_INIT_DIGEST_20261225 = "32dd1d5ef1c0aea12d09c7df1447dc8d6e580772236f410c8f710a69f8019d8c"

# frozen taskbed assets are the E10 assets (read-only; sha-verified against E10 plan_meta)
PLAN_NPZ = e10.PLAN_NPZ
SUITE_VAL = e10.SUITE_VAL
SUITE_TEST = e10.SUITE_TEST
PLAN_META = e10.PLAN_META

# read-only E10 / E8 reference artifacts (never modified)
E10_FULL_RESULTS = ROOT / "plastic_8k_2l_e10_results_full.json"
E10_FAST_RESULTS = ROOT / "plastic_8k_2l_e10_results_fast.json"
E10_FAST_EVAL_DIR = ROOT / "runs" / "plastic_8k_2l_e10" / "fast" / "evals"
E10_FAST_FACT_DIR = ROOT / "runs" / "plastic_8k_2l_e10" / "fast" / "fact_evals"
E10_PLAIN_REF = "e10-plain"
E10_PARAM_PLAIN_REF = "e10-param-plain"
E10_MEM_REF = "e10-memtoken"
E8_PLAIN_REF = "e8-p0-obj001"
E8_FULL_RESULTS = ROOT / "plastic_8k_2l_e8_results_full.json"
E8_PLAIN_FULL_BPB = 1.56955
E8_PLAIN_FAST_BPB = 2.27627
E10_PLAIN_FULL_BPB = 1.56778
E10_PARAM_PLAIN_FULL_BPB = 1.56431
E10_FAST_PLAIN_BPB = 2.27801

# --------------------------------------------------------------------- data / interface constants
VOCAB, CTX, D_MODEL, N_LAYERS = p8.VOCAB, p8.CTX, p8.D_MODEL, m2.N_LAYERS
N_HEADS = m2.N_HEADS
BASE_SEED = 20261224                             # E10b parent seed (read-only reference)
SEED = 20261225                                   # E10c independent REPLICATION seed
DATA_SEED = p8.DATA_SEED                          # 20261224: frozen data/windows/plan unchanged
assert SEED == 20261225 and DATA_SEED == 20261224 and BASE_SEED == 20261224
NTP_SLOTS = p8.NTP_SLOTS                          # 8
NTP_TOKENS_PER_STEP = NTP_SLOTS * CTX             # 2,048
TOKENS_PER_STEP = p8.TOKENS_PER_STEP              # 4,096 (nominal budget unit, same as E10)
D_FF = 1536

# memory-token bank (exact frozen `memory_tokens.MemoryTokenBank` geometry at d=384)
K_TOKENS = 8
BANK_RANK = 64
BANK_MAX_POS = 64
BANK_ADDED_PARAMS = 227840
# E10b position fix: dedicated learned memory-position embedding [K, d] (replaces the
# E10 alias of pos_emb rows 0..K-1)
MEM_POS_PARAMS = K_TOKENS * D_MODEL               # 3,072
MEM_POS_INIT_STD = 0.02
ADDED_PARAMS = BANK_ADDED_PARAMS + MEM_POS_PARAMS  # 230,912
TOTAL_PARAMS = 6786816 + ADDED_PARAMS             # 7,017,728
MEM_CTX = 768                                     # preceding tokens summarized per chunk/task
EARLY_GAP = 256                                   # filler tokens B between early segment A and Q
LAM_FACT = 0.01                                   # memory-term weight (repaired-objective convention)
DROPOUT_P = 0.5                                   # e10b-dropout: per-NTP-window null-memory prob
DROPOUT_RNG_SCHEME = ("numpy default_rng([SEED, step]) .random(8) < p, per NTP slot; "
                      "independent across the 8 windows; deterministic given (SEED, step)")

PLACE_POOL = e10.PLACE_POOL
SUITE_N = e10.SUITE_N

# frozen early-fact plans / suites (identical to E10)
PLAN_STEPS = 34179
CLUSTER_SPAN = e10.CLUSTER_SPAN

# ---- arms (4 new) ----
PRIMARY = "e10b-cond-mem"
SHUFFLED = "e10b-cond-mem-shuffled"
DROPOUT = "e10b-dropout"
POSFIX = "e10b-posfix"
ARMS = (PRIMARY, SHUFFLED, DROPOUT, POSFIX)

ARM_SPECS = {
    PRIMARY: {"kind": "cond", "mode": "mem", "ntp_memory": False, "dropout_p": 0.0,
              "d_ff": D_FF, "base": "2l-p0",
              "role": "PRIMARY selective conditional on-demand memory (dedicated memory "
                      "positions; NTP + standard ruler eval run the plain path)",
              "params": TOTAL_PARAMS, "added_params": ADDED_PARAMS,
              "desc": "2L/8k + MemoryTokenBank(384, K=8, rank=64, max_pos=64) + dedicated "
                      "mem_pos [8,384]; memory tokens prepended ONLY on the early-fact query "
                      "path; NTP and ruler language eval use the plain LM path (trained)"},
    SHUFFLED: {"kind": "cond", "mode": "shuffled", "ntp_memory": False, "dropout_p": 0.0,
               "d_ff": D_FF, "base": "2l-p0",
               "role": "CONTROL (shuffled-memory, conditional): same bank/params/compute, "
                       "memory on the query path written from a different example",
               "params": TOTAL_PARAMS, "added_params": ADDED_PARAMS,
               "desc": "identical to e10b-cond-mem except memory comes from another example "
                       "(early-fact batch roll by 1; next task at eval)"},
    DROPOUT: {"kind": "memtoken", "mode": "mem", "ntp_memory": True, "dropout_p": DROPOUT_P,
              "d_ff": D_FF, "base": "2l-p0",
              "role": "CONTROL (memory dropout): always-on memory on every NTP window + "
                      "dedicated memory positions, 50% of NTP windows get null (zero) memory",
              "params": TOTAL_PARAMS, "added_params": ADDED_PARAMS,
              "desc": "memory read path always available; per-NTP-window null-memory dropout "
                      "p=0.5 (deterministic mask) tests learned use/ignore + position fix "
                      "without explicit conditional routing"},
    POSFIX: {"kind": "memtoken", "mode": "mem", "ntp_memory": True, "dropout_p": 0.0,
             "d_ff": D_FF, "base": "2l-p0",
             "role": "CONTROL (posfix): E10 always-on memory on NTP and ruler chunks with "
                     "dedicated memory positions only (no dropout, no routing)",
             "params": TOTAL_PARAMS, "added_params": ADDED_PARAMS,
             "desc": "isolates the duplicate-position factor (E10 memtoken + dedicated mem_pos)"},
}
MEM_ARMS = ARMS

# ---- frozen-ruler eval modes (standard eval per arm + registered plugs) ----
RULER_MODE_STD = {PRIMARY: "plain", SHUFFLED: "plain", DROPOUT: "mem", POSFIX: "mem"}
RULER_PLUGS = {
    PRIMARY: ("memoff", "forced_mem"),
    SHUFFLED: ("memoff",),
    DROPOUT: ("memoff",),
    POSFIX: ("memoff",),
}
RULER_PLUG_MODE = {"memoff": "plain", "forced_mem": "mem"}
RULER_MODE_DESC = {
    "plain": "plain LM forward, no memory tokens (p8.StreamScorer-equivalent chunk forwards)",
    "mem": "chunk a>0 preceded by K=8 memory tokens written from ids[max(0,a-768):a] of the "
           "same sequence at the dedicated memory positions; chunk a==0 is plain",
    "shuffled": "memory source = next sequence of the same family (not used by E10b arm "
                "standards; kept for completeness)",
}
RULER_PLUG_DESC = {
    "memoff": "memory tokens omitted (plain forward of the same checkpoint)",
    "forced_mem": "FORCED-memory stress diagnostic: K=8 memory tokens written from the "
                  "preceding up-to-768 chunk tokens force-prepended to every ruler chunk a>0 "
                  "(same rule as the always-on arms) using the conditional checkpoint",
}

# ---- early-fact eval modes ----
FACT_MODES = {
    PRIMARY: ("memory", "memoff", "shuffled_eval"),
    SHUFFLED: ("learned", "memoff"),
    DROPOUT: ("memory", "memoff", "shuffled_eval"),
    POSFIX: ("memory", "memoff", "shuffled_eval"),
}
FACT_MODE_DESC = {
    "memory": "learned memory tokens written from the task's early segment A at the dedicated "
              "memory positions, prepended to Q",
    "learned": "the arm's learned interface (shuffled conditional arm: memory written from "
               "the NEXT task's A)",
    "shuffled_eval": "memory written from the NEXT task's A (content-control plug)",
    "memoff": "memory tokens omitted (plain forward of Q)",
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
           "(0.17-0.18 tok/param, far below Chinchilla); pre-registered fast gate only; NOT "
           "semantic evidence about the selective position-safe memory-token interface."),
    FULL: ("INDEPENDENT-SEED REPLICATION at the pre-registered seed 20261225 (E10b parent "
           "used seed 20261224) of the E10b SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE pilot: same "
           "4 arms / architecture / objective / data order rules / ~140M-token budget "
           "(34,179 steps x 4,096 = 139,997,184 tokens; 19.9 tok/param) / frozen endpoints; "
           "pre-registered replication rule; honest negative accepted; no 6L/8k port."),
}

# ---- pre-registered E10c replication readings ----
READ_REPLICATED = "SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE_REPLICATED"
READ_FAILED_FACT = "SELECTIVE_MEMTOKEN_REPLICATION_FAILED_FACT"
READ_FAILED_LANG = "SELECTIVE_MEMTOKEN_REPLICATION_FAILED_LANGUAGE_HARM"
READ_FAILED_UNCLEARED = "SELECTIVE_MEMTOKEN_REPLICATION_FAILED_UNCLEARED"
READ_ALL = (READ_REPLICATED, READ_FAILED_FACT, READ_FAILED_LANG, READ_FAILED_UNCLEARED)


def replication_reading(primary_cleared, attn_unused, lang_harm, retention_ok,
                        memoff_ok, l_a, l_b):
    """Pre-registered E10c replication reading (identical conditions to E10b's candidate)."""
    if (not primary_cleared) or attn_unused:
        return READ_FAILED_FACT
    if lang_harm or (not retention_ok) or (not memoff_ok):
        return READ_FAILED_LANG
    if not (l_a and l_b):
        return READ_FAILED_UNCLEARED
    if l_a and l_b and retention_ok and memoff_ok:
        return READ_REPLICATED
    return READ_FAILED_UNCLEARED

# ---- pre-registered statistics / floors / margins ----
N_BOOT = 4000
HOLM_M_FACT = 5                    # F-A..F-E early-fact comparisons
HOLM_M_LM = 4                      # L-A..L-D lm_block BPB comparisons vs read-only E10 refs
HOLM_M_HARM = 4                    # cloze_open / cloze_mc / recall_near vs e10-plain (4 arms)
HOLM_M_RECALL = 3                  # recall_far secondary: cond-mem vs plain / param-plain / E8
HOLM_M_STRESS = 3                  # forced-memory stress paired no-harm family (3 families)
FACT_FLOOR = 0.30                  # informative floor: >= 30% (above the 25% 4-way chance)
PRIMARY_TOP1_MIN = 0.90            # card requirement: >= 90% early-fact test top-1
LANG_NI_MARGIN_BPB = 0.02
ATTN_UNUSED_MASS = 0.02            # mean attn mass on memory tokens < this => interface unused
MEM_NORM_MIN = 0.01                # memory norm collapse threshold (fast gate / fact-failed)
LANG_RECOVERY_BPB_MAX = 1.76955    # e8-p0-obj001 full plain 1.56955 + 0.20
FAST_BPB_TOL = 0.03

# pre-registered comparison families
# (a_arm, a_mode, b_arm_or_e10ref, b_mode, label, kind)
FACT_COMPARISONS = (
    (PRIMARY, "memory", SHUFFLED, "learned",
     "F-A cond-mem vs shuffled-memory conditional arm (memory-content control)", "paired"),
    (PRIMARY, "memory", E10_PARAM_PLAIN_REF, "truncated",
     "F-B cond-mem vs read-only E10 param-matched plain e10-param-plain (parameter/"
     "optimization control)", "e10ref"),
    (PRIMARY, "memory", E10_PLAIN_REF, "truncated",
     "F-C cond-mem vs read-only E10 plain 2L/8k baseline e10-plain (truncated LM)", "e10ref"),
    (PRIMARY, "memory", E10_PLAIN_REF, "note",
     "F-D cond-mem vs read-only E10 external-note prompt baseline e10-plain[note]", "e10ref"),
    (PRIMARY, "memory", PRIMARY, "memoff",
     "F-E cond-mem learned vs own memory-off plug (same-backbone memory readout effect)",
     "paired"),
)
LM_COMPARISONS = (
    (PRIMARY, E10_PLAIN_REF, "L-A cond-mem (standard plain path) vs read-only e10-plain"),
    (PRIMARY, E10_PARAM_PLAIN_REF, "L-B cond-mem (standard plain path) vs read-only e10-param-plain"),
    (DROPOUT, E10_PLAIN_REF, "L-C dropout (always-on memory) vs read-only e10-plain"),
    (POSFIX, E10_PLAIN_REF, "L-D posfix (always-on memory, dedicated positions) vs read-only e10-plain"),
)
WITHIN_LM_CONTRASTS = (
    (PRIMARY, DROPOUT, "W-A cond-mem vs dropout (paired in-bundle arm contrast)"),
    (PRIMARY, POSFIX, "W-B cond-mem vs posfix (paired in-bundle arm contrast)"),
    (PRIMARY, SHUFFLED, "W-C cond-mem vs cond-mem-shuffled (paired in-bundle arm contrast)"),
)
RECALL_COMPARISONS = (
    (PRIMARY, E10_PLAIN_REF, "R-A cond-mem vs read-only e10-plain"),
    (PRIMARY, E10_PARAM_PLAIN_REF, "R-B cond-mem vs read-only e10-param-plain"),
    (PRIMARY, E8_PLAIN_REF, "R-C cond-mem vs read-only E8 plain e8-p0-obj001 (point only)"),
)
NO_HARM_FAMILIES = ("cloze_open", "cloze_mc", "recall_near")

# read-only E10 ref fact keys inside plastic_8k_2l_e10_results_full.json
E10_FACT_REF_KEY = {
    (E10_PLAIN_REF, "truncated"): "e10-memtoken[memory]_vs_e10-plain[truncated]",
    (E10_PLAIN_REF, "note"): "e10-memtoken[memory]_vs_e10-plain[note]",
    (E10_PARAM_PLAIN_REF, "truncated"): "e10-memtoken[memory]_vs_e10-param-plain[truncated]",
}
E10_RECALL_REF_KEY = {
    E10_PLAIN_REF: "e10-memtoken_vs_e10-plain",
    E10_PARAM_PLAIN_REF: "e10-memtoken_vs_e10-param-plain",
}
E10_FAST_FACT_FILE = {
    (E10_PLAIN_REF, "truncated"): "fact_e10-plain_truncated.json",
    (E10_PLAIN_REF, "note"): "fact_e10-plain_note.json",
    (E10_PARAM_PLAIN_REF, "truncated"): "fact_e10-param-plain_truncated.json",
}

# ---- frozen / parent hashes (pinned before any E10b run) ----
PARENT_SHA256 = dict(e10.PARENT_SHA256)
PARENT_SHA256.update({
    "plastic_8k_2l_e10.py": "198f9890c50333a0d1a624db2e7d35f493458841fbce3f6c7afa15512f678bbd",
    "plastic_8k_2l_e10_protocol.md": "a8d82fda8b3bcf7c5c4b81a0b7afd11803ef2c2ba859b88b3d95b702ac0dfa14",
    "configs/plastic_8k_2l_e10.json": "f1f38b11574eb919f0ba4dbc8f5c6f9bd2ad2f59627c63aee93d64ea9077f91a",
    "plastic_8k_2l_e10_results_full.json": "7327f9ae366f5db55572a6db9fc823c0f3318e6e2a8a9def9f4abcb235eeb1d1",
    "plastic_8k_2l_e10_results_full.md": "cf7aa23112e177fc46028dc3eb2478ec82a6dcac7a9bc299171d740ecece110b",
    "plastic_8k_2l_e10_results_fast.json": "64562d7163c49c651bcbcb9072c8da22a8425c839c6b6c8f237ca8f8003e3e37",
    "runs/plastic_8k_2l_e10/plan_meta.json": "0e56bcd5106df8932cf986c0a431e4b46f350a054e66b30259bb185f0e45110e",
    "runs/plastic_8k_2l_e10/earlyfact_plan_train.npz": "f4ff470b86d333f042b7e70bcfcdc4a3f13af269ba6333ace4cb3f8b041e73ba",
    "runs/plastic_8k_2l_e10/earlyfact_suite_val.jsonl": "c31ac803476eec63e5d1d80216f984fb6da3a038e7c642d369c5c899d11417da",
    "runs/plastic_8k_2l_e10/earlyfact_suite_test.jsonl": "4e1c6ce9c94f667cfe5b807dae68c77303384b933946c87f548e1fde3006c90d",
    "runs/plastic_8k_2l_e10/leakage_e10.json": "b6754ab7d57f6bbe903fb34df2a2b1e9fffbd8de098120e116106f27924c110e",
    "runs/plastic_8k_2l_e10/fast/evals/eval_e10-plain.json": "7e7800edb45327a8f7ff79d007fe91b7bddb2443d9f4cf7851dc8522b883b4a3",
    "runs/plastic_8k_2l_e10/fast/evals/eval_e10-param-plain.json": "ec4a2ac5db7dded42be200069a8b1597f7e00870e697a27d91422cf31f43bbd2",
    "runs/plastic_8k_2l_e10/fast/fact_evals/fact_e10-plain_truncated.json": "7daf170e711f6b8a46d1cf8293e22718c3d0044107db594c33c220f5c1f5b9f7",
    "runs/plastic_8k_2l_e10/fast/fact_evals/fact_e10-plain_note.json": "de64b71fca216baad3a2b5c4193504d821611ea38b28e047a0a0dc93f8240d19",
    "runs/plastic_8k_2l_e10/fast/fact_evals/fact_e10-param-plain_truncated.json": "63626ecaa7c4825072477470dc2c0d0cfbf2fd2e86cf76a8c94ea643658efa05",
    # ---- E10b read-only PARENT (replication source; bitwise-untouched check) ----
    "plastic_8k_2l_e10b.py": "e6e425891042c09ee764aaeeeadedee15b48517b56b742e8b2d7ffefc5881c7f",
    "plastic_8k_2l_e10b_protocol.md": "7e5cf6d8d6e92e761a29a0f2bf1bb66881e2cd3a8fa07f4a0b01694ed01f23eb",
    "configs/plastic_8k_2l_e10b.json": "4466f664be63048ed9120b855581da84fa3ffb87f255c2da9952f38374b83b33",
    "plastic_8k_2l_e10b_results_fast.json": "886cdf9a366636a6e66deddd1faf0f31052c5003657f40d96ca941beefbb81ec",
    "plastic_8k_2l_e10b_results_fast.md": "f8adbaa99798ba021ebc505a0dc018df777e67b76578e74298d951c5c071dc82",
    "plastic_8k_2l_e10b_results_full.json": "5fb9ce347686aac1a3480dbfe002ed62534ba00688d7c78abd9e182ae732dbcc",
    "plastic_8k_2l_e10b_results_full.md": "5af4aa607cdd2438e799217eef4b1ca13af1d3869b6ba75a7e8c32b0550cfae6",
    "tests/test_plastic_8k_2l_e10b.py": "acbb2f7b6661554697d529660a3683f7461018976f3a62f3b5ee1b7894cd390f",
    "local_plastic_8k_2l_e10b_run.sh": "59f29a93d26537be5519586ff50576f7f09a9379617c70408874c06412b89cb4",
    "rental_e10b_run.sh": "f899ea1af1b6f8d1249c505fd84530a0a33c09c916bffbce952cc2fbf6ffeabf",
    "build_e10b_rental_bundle.sh": "00f76397ddf624adfb3558ffee5418edce35f1de049abe574187bbbb4a71d357",
    "runs/plastic_8k_2l_e10b/leakage_e10b.json": "8d96f9e0e67764c6618cd9a32f2c9e258fe2a4ae162db2c6e6b5a3e76131c632",
    "runs/plastic_8k_2l_e10b/audit_2l_e10b.json": "59f1b1e497e43b8fc58d97e453fb9d39ccc30ae91b7d41e5ac0c73b78e91fa90",
    "runs/plastic_8k_2l_e10b/sanity.json": "7f9b9328788b640a2211fe76d6e90f7c04f370c6d01bbda56acd9d6e6218711a",
})
# Optional E10b fast artifacts: checked when present locally (not shipped in rental bundle)
E10B_OPTIONAL_SHA256 = {
    "runs/plastic_8k_2l_e10b/fast/evals/eval_e10b-cond-mem-shuffled.json": "3cfcd7a982842f5b0acf621fbde3ddfc5f13230f779ff250054176eb257c7262",
    "runs/plastic_8k_2l_e10b/fast/evals/eval_e10b-cond-mem-shuffled_plug_memoff.json": "bbc748d0ea7d4b21f7b5a8794cb7297bce35f3db7d68882f087bad499e144e71",
    "runs/plastic_8k_2l_e10b/fast/evals/eval_e10b-cond-mem.json": "a3d323b40cee71fa13c4cd94915513971daf952d3481e73e810418caa49dee80",
    "runs/plastic_8k_2l_e10b/fast/evals/eval_e10b-cond-mem_plug_forced_mem.json": "21d82d56895898e40c83eb440294f3646ed7b221980c9ba552ff4c1053366a45",
    "runs/plastic_8k_2l_e10b/fast/evals/eval_e10b-cond-mem_plug_memoff.json": "9a2f9084d721c24d0c5901e4c1ab8aa1891b920fab4133b10866c2e39d58305b",
    "runs/plastic_8k_2l_e10b/fast/evals/eval_e10b-dropout.json": "ba98efafdeaee53c142e325352f95608251b1fad0b95d19bf07d6e239e157457",
    "runs/plastic_8k_2l_e10b/fast/evals/eval_e10b-dropout_plug_memoff.json": "fab6f48f966f637324dab58668713087e1d6555a5d6a9812f15ab246fd39bd6a",
    "runs/plastic_8k_2l_e10b/fast/evals/eval_e10b-posfix.json": "1532584ca0a18797f3b9fd4582c30d00cc683a45714c544a37fd4daf7fe2239c",
    "runs/plastic_8k_2l_e10b/fast/evals/eval_e10b-posfix_plug_memoff.json": "ee1b474964408ff58899ce8e53bc9e77679d5b21dfaffc5e0e41bd6f5b4835dc",
    "runs/plastic_8k_2l_e10b/fast/fact_evals/fact_e10b-cond-mem-shuffled_learned.json": "078dcb2686e081d4c9a0219c70bfcb6cf4151f54bf974f96daa84582517b1c72",
    "runs/plastic_8k_2l_e10b/fast/fact_evals/fact_e10b-cond-mem-shuffled_memoff.json": "800082975723ffaabea8811edca8823c0d01b3a4ebbd83d051fc80970e1e06e5",
    "runs/plastic_8k_2l_e10b/fast/fact_evals/fact_e10b-cond-mem_memoff.json": "f6933653500fb44184ae38245541b10549b39dae3ab98fc65434396e16fc8980",
    "runs/plastic_8k_2l_e10b/fast/fact_evals/fact_e10b-cond-mem_memory.json": "2e2cb2d9b01befa3af7d5565db33778decf2f5a8cde3478c328aa5c0c7bc3b48",
    "runs/plastic_8k_2l_e10b/fast/fact_evals/fact_e10b-cond-mem_shuffled_eval.json": "5fe15a891a8c26f83c9d13eadf93e3255220b3e47539c8d076404c726fc02124",
    "runs/plastic_8k_2l_e10b/fast/fact_evals/fact_e10b-dropout_memoff.json": "5ea3c48c8f8d7721a602779431e91af824eb90822e6e04123ab00032301738b6",
    "runs/plastic_8k_2l_e10b/fast/fact_evals/fact_e10b-dropout_memory.json": "26d41192858bd230936839d8cc74f6c251a223a3e5c019f57b25f4f560b6b0b1",
    "runs/plastic_8k_2l_e10b/fast/fact_evals/fact_e10b-dropout_shuffled_eval.json": "0aa09bfe8f2c12591301c3466af0de2c874f35c3bf0f3b312767a7bd446fdbfc",
    "runs/plastic_8k_2l_e10b/fast/fact_evals/fact_e10b-posfix_memoff.json": "737dcbf25b320f0cce24d84d28e935a1404201c9f0192b912309ec6ccbb4efb9",
    "runs/plastic_8k_2l_e10b/fast/fact_evals/fact_e10b-posfix_memory.json": "fe1c44d0476c3eaf8a1bd9c66cc5b00ee8e87dc61675466da124b1ef67e57e33",
    "runs/plastic_8k_2l_e10b/fast/fact_evals/fact_e10b-posfix_shuffled_eval.json": "980bb5c70169693f3fa49b9a4a91fc8007813a215a042391057bcd532e6bac71",
    "runs/plastic_8k_2l_e10b/fast/val/val_e10b-cond-mem-shuffled.json": "6b395eb53ae602b8916dc36163d84104293a916886e9a680f89bcb04689e6361",
    "runs/plastic_8k_2l_e10b/fast/val/val_e10b-cond-mem.json": "fea380066585ea2b283e02f1d8e071c62022d43e669062f407e5e397132e2129",
    "runs/plastic_8k_2l_e10b/fast/val/val_e10b-dropout.json": "9fc47a9f0d98f05454cfa49bac0deb006ef3520376430faafa1ef8cde6a5a7ed",
    "runs/plastic_8k_2l_e10b/fast/val/val_e10b-posfix.json": "f25d6a5fab6da8631949f13000df567f20a106f3b9d181d2c9668ce8915b386f",
    "runs/plastic_8k_2l_e10b/fast/e10b-cond-mem/train.json": "3dbc087cb3ef142063ad8835db0cb97552ebac26028f8c061001fd16fdb59d81",
    "runs/plastic_8k_2l_e10b/fast/e10b-cond-mem/run_meta.json": "938dd02d6408c3488c99107c48d7022a0f109b511bb6e8b611d56e37a63573a9",
    "runs/plastic_8k_2l_e10b/fast/e10b-cond-mem/train_log.jsonl": "b61c06d36cd1b5b202a5941871c313696f29895f431f6fe346c09f88aed4a268",
    "runs/plastic_8k_2l_e10b/fast/e10b-cond-mem-shuffled/train.json": "646a39d6b022e6e109da2b0aa92b533efa778ba6782664b610d9b371b77f4715",
    "runs/plastic_8k_2l_e10b/fast/e10b-cond-mem-shuffled/run_meta.json": "c0342b6ec947ecc315198e194afecadf324810c9be346d955f882c72bb1b0e4e",
    "runs/plastic_8k_2l_e10b/fast/e10b-cond-mem-shuffled/train_log.jsonl": "a4cc2fe3e9b91c6a12e804fbe7061f0c5c2afdc067154f6af01d4011cbcec591",
    "runs/plastic_8k_2l_e10b/fast/e10b-dropout/train.json": "f97e09796b63f64d1ee38839397cc29831f1fa68593a0b4d3ecddf4b03758e30",
    "runs/plastic_8k_2l_e10b/fast/e10b-dropout/run_meta.json": "edaada04ba971a4b373483f0bb82afcac7c7875b172a65ee005e811548b50ee9",
    "runs/plastic_8k_2l_e10b/fast/e10b-dropout/train_log.jsonl": "64d8fae1f99633830103b234b7a5b4d4d5810bd8d0329f8c04276142188e75cc",
    "runs/plastic_8k_2l_e10b/fast/e10b-posfix/train.json": "60edfe3bc09c9c6764c876264c124ce4057d6e9b0e8180afe1b8623fc724aa90",
    "runs/plastic_8k_2l_e10b/fast/e10b-posfix/run_meta.json": "2e250b762dc9e0df1b70fff8aa763c6a1db21ada704a588dfbc0923b53d475f9",
    "runs/plastic_8k_2l_e10b/fast/e10b-posfix/train_log.jsonl": "7531b96948d9a194f652d1fdd3634e5cb924352b94325494ae7fc311ca4eb027",
}
# E10b fast checkpoints: verify on-disk checkpoint bytes against the sha256 recorded in the
# pinned E10b train.json (transitive bitwise check of the seed-20261224 trained checkpoints)
E10B_FAST_CKPT_REL = {
    arm: f"runs/plastic_8k_2l_e10b/fast/{arm}/ckpt.pt"
    for arm in ("e10b-cond-mem", "e10b-cond-mem-shuffled", "e10b-dropout", "e10b-posfix")
}
FROZEN_SHA256 = dict(e10.FROZEN_SHA256)
FROZEN_V1_TASKS_SHA = e10.FROZEN_V1_TASKS_SHA


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    if not p.exists():
        return None
    import hashlib
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def init_digest(model, bank=None) -> str:
    """Deterministic sha256 over sorted state_dict tensors (backbone + mem_pos + bank)."""
    import hashlib
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        t = sd[k].detach().float().contiguous()
        h.update(k.encode())
        h.update(t.numpy().tobytes())
    if bank is not None:
        bsd = bank.state_dict()
        for k in sorted(bsd):
            t = bsd[k].detach().float().contiguous()
            h.update(("bank." + k).encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except Exception:
        return str(path)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, Path):
        return str(o)
    return o


def budget_dir(budget: str) -> Path:
    return ART / budget


def train_dir(budget: str, arm: str) -> Path:
    return budget_dir(budget) / arm


def evals_dir(budget: str) -> Path:
    return budget_dir(budget) / "evals"


def fact_dir(budget: str) -> Path:
    return budget_dir(budget) / "fact_evals"


def val_dir(budget: str) -> Path:
    return budget_dir(budget) / "val"


def results_paths(budget: str):
    return (ROOT / f"plastic_8k_2l_e10c_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e10c_results_{budget}.md")


def budget_spec(budget: str) -> dict:
    b = dict(BUDGETS[budget])
    b["budget"] = budget
    b["tokens_per_step"] = TOKENS_PER_STEP
    b["tokens_total"] = int(b["steps"]) * TOKENS_PER_STEP
    b["seed"] = SEED
    b["lam_fact"] = LAM_FACT
    b["pre_registered"] = True
    b["tokens_per_param"] = {a: round(b["tokens_total"] / ARM_SPECS[a]["params"], 3) for a in ARMS}
    b["evidence_label"] = EVIDENCE_LABEL[budget]
    return b


# ===================================================================== interface spec
def interface_spec() -> dict:
    return {
        "kind": "selective, position-safe attention-read memory-token bank "
                "(frozen memory_tokens.MemoryTokenBank + dedicated learned memory positions)",
        "position_fix": {
            "memory_positions": "dedicated learned mem_pos embedding [K=8, d=384] "
                                "(3,072 params, N(0, 0.02^2) init, part of the model state "
                                "dict / checkpoint); memory token k input = mem_k + "
                                "mem_pos[k], k = 0..K-1",
            "query_positions": "query tokens keep their exact plain positions: "
                               "x_q[t] = tok_emb(q_t) + pos_emb[t], t = 0..T-1 "
                               "(pos_emb rows 0..CTX-1, unchanged plain 2L/8k path); no query "
                               "token is shifted or dropped",
            "disjointness": "memory tokens NEVER use pos_emb rows 0..K-1 and query tokens "
                            "NEVER use mem_pos; query position numbering is identical to the "
                            "plain path (audited: perturbing pos_emb rows 0..K-1 leaves "
                            "memory-token forwards unchanged; perturbing mem_pos does not "
                            "affect the plain path)",
            "forward_length": "K + T <= 264 (K=8, T<=256); end-aligned <=256-token chunking "
                              "identical to p8.StreamScorer / p8.eval_family lm_block",
            "why": "E10 aliased memory positions with query positions 0..K-1 (pos_emb rows "
                   "0..7 used twice); the dedicated memory embedding removes the duplicate "
                   "absolute positions",
        },
        "writer": {
            "class": "memory_tokens.MemoryTokenBank(d_model=384, n_tokens=8, rank=64, max_pos=64)",
            "params": BANK_ADDED_PARAMS,
            "input": "tok_emb(early segment A).detach() (detached token embeddings; no gradient "
                     "into tok_emb through the write path)",
            "write_rule": "learned attention pool over A token embeddings (pool_query + "
                          "pool_pos[:T] when T <= 64) -> down(384->64) -> tanh -> up(64->K*d) "
                          "+ summary * token_gain + token_bias -> K=8 memory vectors [B,K,384]",
            "no_vocab_head": True,
        },
        "reader": {
            "how": "memory tokens are prepended to the query chunk's input embeddings: "
                   "x = [m_0 + mem_pos[0] .. m_{K-1} + mem_pos[K-1], tok_emb(Q) + pos_emb(0..|Q|-1)]; "
                   "the LM's own causal self-attention reads them; logits = head(ln_f(blocks(x)))",
            "no_additive_residual": "no additive residual output path, no learned readout head, "
                                    "no logits bias: memory tokens enter only as input "
                                    "embeddings in the attention context (audited: zero qkv -> "
                                    "memory effect <= 1e-6 bitwise)",
            "output_slice": "query logits = logits[K : K+T]",
        },
        "conditional_routing": {
            "primary": "e10b-cond-mem: memory tokens are prepended ONLY on the early-fact / "
                       "retrieval-query path (A -> K memory tokens -> Q). Ordinary NTP windows "
                       "and the standard frozen-ruler language evaluation run the PLAIN LM "
                       "path with no memory tokens (model.forward_chunk).",
            "training": "the plain NTP path is TRAINED jointly from scratch: loss = "
                        "CE_ntp_plain(8 frozen windows, 2,048 targets) + 0.01 * CE_fact_memory"
                        "(2 frozen early-fact tasks); no memory tokens in CE_ntp; writer + "
                        "mem_pos receive CE_fact gradient only; no memory gradient through the "
                        "detached writer input; no additive residual readout/head/logits bias",
            "shuffled_control": "e10b-cond-mem-shuffled: identical routing/params/compute; "
                                "memory on the query path written from a different example "
                                "(early-fact batch roll by 1; next task at eval); labels are "
                                "the task's own",
        },
        "memory_dropout": {
            "arm": "e10b-dropout",
            "rule": "memory available on every NTP window as in the always-on arms, but each "
                    "of the 8 NTP windows is independently nulled with p=0.5: mask = "
                    "numpy.random.default_rng([SEED, step]).random(8) < 0.5 (deterministic "
                    "given (SEED, step), independent of device/adam state); a nulled window's "
                    "memory is K zero vectors at the dedicated memory positions (slots "
                    "present, no content)",
            "fact_path": "the early-fact query path memory is ALWAYS on (dropout applies to "
                         "NTP windows only)",
            "eval": "dropout is OFF at evaluation (memory always on for the arm's learned "
                    "interface)",
        },
        "inference_interface_ruler": {
            "standard_cond": "e10b-cond-mem / e10b-cond-mem-shuffled: mode 'plain' — every "
                             "chunk a plain forward, NO memory tokens on ruler language tasks",
            "standard_always_on": "e10b-dropout / e10b-posfix: mode 'mem' — chunk [a, a+256) "
                                  "with a > 0 preceded by K memory tokens written from "
                                  "ids[max(0,a-768):a] at the dedicated memory positions; "
                                  "chunk a == 0 is plain",
            "memoff_plug": "any arm @memoff: plain forward of the same checkpoint",
            "forced_mem_plug": "e10b-cond-mem @forced_mem: FORCED-memory stress diagnostic — "
                               "memory tokens written from ids[max(0,a-768):a] are "
                               "force-prepended to every ruler chunk a>0 (descriptive only)",
            "val_nll": "trunk-only plain single-chunk forward on the fixed 960-window val grid "
                       "for every arm; plus a with-memory val diagnostic for the always-on arms",
        },
    }


def efficiency_spec() -> dict:
    base = m2.flops_per_token("2l-p0", T=CTX)["total"]            # 13,764,096
    per_pos = base / CTX                                           # ~53,766 FLOPs / token pos
    writer_flops_step = 2 * (2 * 60 * D_MODEL + 2 * D_MODEL * BANK_RANK
                             + 2 * BANK_RANK * K_TOKENS * D_MODEL)
    mem_pos_step = 2 * K_TOKENS * per_pos                          # 2 fact queries
    ntp_mem_pos_step = NTP_SLOTS * K_TOKENS * per_pos              # 8 NTP windows
    added_always_on = writer_flops_step + mem_pos_step + ntp_mem_pos_step
    added_cond = writer_flops_step + mem_pos_step
    total = ARM_SPECS[PRIMARY]["params"]
    ref_total = 7014144                                            # E10 e10-param-plain
    return {
        "bank_added_params": BANK_ADDED_PARAMS,
        "mem_pos_added_params": MEM_POS_PARAMS,
        "added_params_total": ADDED_PARAMS,
        "e10b_total_params": total,
        "plain_total_params": 6786816,
        "e10_param_plain_total_params": ref_total,
        "e10_param_plain_vs_e10b_delta": int(ref_total - total),
        "e10_param_plain_ratio_of_e10b": round(ref_total / total, 5),
        "base_flops_per_token_T256": int(base),
        "flops_per_token_position": round(per_pos, 1),
        "writer_flops_per_step_2tasks": int(writer_flops_step),
        "memory_token_forward_flops_per_step_always_on": int(ntp_mem_pos_step + mem_pos_step),
        "memory_token_forward_flops_per_step_cond": int(mem_pos_step),
        "added_flops_per_nominal_token_cond": round(added_cond / TOKENS_PER_STEP, 1),
        "added_flops_per_nominal_token_always_on": round(added_always_on / TOKENS_PER_STEP, 1),
        "added_flops_ratio_vs_base_cond": round((added_cond / TOKENS_PER_STEP) / base, 6),
        "added_flops_ratio_vs_base_always_on": round((added_always_on / TOKENS_PER_STEP) / base, 6),
        "ntp_forward_tokens_per_step_cond": int(NTP_TOKENS_PER_STEP),
        "ntp_forward_tokens_per_step_always_on": int(NTP_SLOTS * (CTX + K_TOKENS)),
        "e8_reference": {"engram_added_params": 280106, "engram_added_flops_per_token": 853151,
                         "engram_added_flops_ratio_vs_plain": 0.061999},
        "note": ("analytic matmul FLOPs (2 x MACs). Cond arms: writer on the 2 early-fact "
                 "segments + K=8 memory positions on the 2 fact queries only (NTP and ruler "
                 "language forwards are plain). Always-on arms: additionally K=8 memory "
                 "positions in every one of the 8 NTP windows. Nominal budget unit remains "
                 "4,096 tokens/step (2,048 NTP targets + 2 early-fact tasks x (256-token gap "
                 "+ <=60-token fact + query)). mem_pos is an elementwise add (no extra MACs)."),
    }


# ===================================================================== model / interface
class MemPosTwoLLM(m2.TwoLLM):
    """2L/8k backbone + a dedicated learned memory-position embedding mem_pos [K, d].

    Backbone init stream is bitwise identical to ``m2.TwoLLM`` (super().__init__ runs the
    exact parent init; mem_pos is created AFTER it).  mem_pos is used ONLY for memory
    tokens (forward_with_memory); the plain path (forward_chunk / plain_query_logits)
    never touches it.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        d = int(cfg["d_model"])
        self.mem_pos = nn.Parameter(torch.empty(K_TOKENS, d))
        nn.init.normal_(self.mem_pos, mean=0.0, std=MEM_POS_INIT_STD)


def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown E10c arm {arm}")
    spec = ARM_SPECS[arm]
    if tiny:
        cfg = dict(m2.TINY_CFG_2L)
    else:
        cfg = {"name": "plastic_8k_2l_e10b", "vocab_size": VOCAB, "d_model": D_MODEL,
               "n_layers": N_LAYERS, "n_heads": N_HEADS, "d_ff": int(spec["d_ff"]),
               "ctx": CTX, "dropout": 0.0, "plastic_heads": m2.PLASTIC_H,
               "plastic_dk": m2.DK, "plastic_dv": m2.DV, "plastic_kwta": m2.KWTA}
    cfg.update({"layout_2l": m2.LAYOUT_PLAIN, "plastic_kind": "none", "plastic_layers": [],
                "replace_blocks": [], "arm": arm, "card_e10c": CARD, "seed": int(seed),
                "mem_kind": spec["kind"], "mem_mode": spec["mode"],
                "ntp_memory": bool(spec["ntp_memory"]), "dropout_p": float(spec["dropout_p"]),
                "k_tokens": K_TOKENS, "mem_pos": True,
                "turns_note": "plain 2L/8k skeleton + attention-read memory-token bank + "
                              "dedicated learned memory positions (E10b; no plastic, no "
                              "engram, no additive readout)"})
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    """Build (model, bank, cfg).  Backbone init stream identical across the 4 E10b arms (and
    == m2.build_model('2l-p0') bitwise); mem_pos is created after the backbone; the bank is
    created after the model."""
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = MemPosTwoLLM(cfg)
    bank = MemoryTokenBank(int(cfg["d_model"]), n_tokens=K_TOKENS, rank=BANK_RANK,
                           max_pos=BANK_MAX_POS)
    if device is not None:
        model = model.to(device)
        bank = bank.to(device)
    return model, bank, cfg


def analytic_param_breakdown(arm: str, tiny: bool = False) -> dict:
    spec = ARM_SPECS[arm]
    d = int(m2.TINY_CFG_2L["d_model"]) if tiny else D_MODEL
    d_ff = int(m2.TINY_CFG_2L["d_ff"]) if tiny else int(spec["d_ff"])
    L, V, T = N_LAYERS, VOCAB, CTX
    emb = V * d + T * d + 2 * d
    attn = L * (2 * d + 3 * d * d + d * d)
    mlp = L * (2 * d + 2 * d * d_ff)
    bank = (d + BANK_MAX_POS + (d * BANK_RANK + BANK_RANK)
            + BANK_RANK * K_TOKENS * d + 2 * K_TOKENS * d)
    mem_pos = K_TOKENS * d
    d_ff_plain = int(m2.TINY_CFG_2L["d_ff"]) if tiny else D_FF
    added = bank + mem_pos + mlp - L * (2 * d + 2 * d * d_ff_plain)
    return {"total": emb + attn + mlp + bank + mem_pos, "added_vs_plain": int(added),
            "embedding": emb, "attention": attn, "mlp": mlp, "bank": bank, "mem_pos": mem_pos,
            "n_attn_layers": L, "d_ff": d_ff, "layout": "plain_2l_e10b",
            "k_tokens": K_TOKENS, "bank_rank": BANK_RANK}


def flops_per_token(arm: str, T: int = CTX) -> dict:
    spec = ARM_SPECS[arm]
    base = e10._base_flops(int(spec["d_ff"]), T=T)
    out = dict(base)
    eff = efficiency_spec()
    if spec["ntp_memory"]:
        out["memory_interface"] = int(round(eff["added_flops_per_nominal_token_always_on"]))
    else:
        out["memory_interface"] = int(round(eff["added_flops_per_nominal_token_cond"]))
    out["total"] = int(base["total"] + out["memory_interface"])
    out["arm"] = arm
    return out


def _a_embeddings(model, a_ids_list):
    """Padded detached token embeddings [B,T,d] + bool mask [B,T]."""
    dev = next(model.parameters()).device
    d = int(model.cfg["d_model"])
    B = len(a_ids_list)
    maxA = max([len(a) for a in a_ids_list] + [1])
    A = torch.zeros(B, maxA, d, device=dev)
    M = torch.zeros(B, maxA, dtype=torch.bool, device=dev)
    for i, a in enumerate(a_ids_list):
        if len(a):
            ids = torch.as_tensor(list(a), dtype=torch.long, device=dev)
            A[i, :len(a)] = model.tok_emb(ids).detach().float()
            M[i, :len(a)] = True
    return A, M


def write_memory(model, bank, a_ids_list):
    """mem [B,K,d] written from the (detached) early segment A of each row."""
    A, M = _a_embeddings(model, a_ids_list)
    return bank.write(A, mask=M)


def forward_with_memory(model, mem, q_ids, q_lens, want_attn=False):
    """Query forward with K memory tokens prepended at DEDICATED memory positions (E10b).

    mem [B,K,d]; q_ids [B,T] padded; q_lens [B].  Positions: memory token k uses the
    dedicated learned embedding mem_pos[k] (k=0..K-1); query tokens use pos_emb rows
    0..T-1 — their exact plain positions (no shift, no dropped token).  Memory tokens never
    use pos_emb; query tokens never use mem_pos.  Returns logits [B,K+T,V] (and attention
    diagnostics when want_attn=True).
    """
    B, K, d = mem.shape
    T = int(q_ids.shape[1])
    dev = q_ids.device
    if K != K_TOKENS:
        raise ValueError(f"expected K={K_TOKENS} memory tokens, got {K}")
    if T > CTX:
        raise ValueError(f"query length {T} exceeds ctx {CTX}")
    if getattr(model, "mem_pos", None) is None:
        raise RuntimeError("model has no mem_pos embedding (not an E10b memory model)")
    mem_in = mem + model.mem_pos.unsqueeze(0).to(dtype=mem.dtype)          # dedicated positions
    pos_q = model.pos_emb(torch.arange(T, device=dev))
    q_in = model.tok_emb(q_ids) + pos_q.unsqueeze(0)                        # exact plain positions
    x = torch.cat([mem_in, q_in], dim=1)
    x = model.drop(x)
    stats = []
    q_lens = q_lens.to(dev).long()
    for blk in model.blocks:
        if want_attn:
            x, p = e10.block_with_attn(blk, x)
            last = K + q_lens - 1                                   # [B] scoring positions
            ar = torch.arange(B, device=dev)
            m_last = p[ar, :, last, :K].sum(-1).mean(dim=1)          # [B] mean over heads
            m_qmean = torch.zeros(B, device=dev)
            for i in range(B):
                Lq = int(q_lens[i])
                m_qmean[i] = p[i, :, K:K + Lq, :K].sum(-1).mean()
            stats.append({"last": m_last.detach(), "qmean": m_qmean.detach()})
        else:
            x = blk(x)
    logits = model.head(model.ln_f(x))
    return (logits, stats) if want_attn else logits


def plain_query_logits(model, q_ids, q_lens):
    logits, _h, _st, _ls = model.forward_chunk(q_ids, state=None)
    ar = torch.arange(q_ids.shape[0], device=q_ids.device)
    return logits[ar, q_lens.to(q_ids.device).long() - 1]


def _pad_q(q_ids_list, device):
    maxQ = max([len(q) for q in q_ids_list] + [1])
    Q = torch.zeros(len(q_ids_list), maxQ, dtype=torch.long, device=device)
    for i, q in enumerate(q_ids_list):
        if len(q):
            Q[i, :len(q)] = torch.as_tensor(list(q), dtype=torch.long, device=device)
    lens = torch.tensor([max(1, len(q)) for q in q_ids_list], dtype=torch.long, device=device)
    return Q, lens


# ===================================================================== training step
def ntp_dropout_mask(step: int, slots: int = NTP_SLOTS, p: float = DROPOUT_P) -> np.ndarray:
    """Deterministic per-NTP-window null-memory dropout mask for step `step` (e10b-dropout)."""
    rng = np.random.default_rng([int(SEED), int(step)])
    return rng.random(int(slots)) < float(p)


def e10c_step_loss(model, bank, mm, win_row, book_start, tasks, device, arm,
                   step: int = 0, lam_fact: float = LAM_FACT, lam_ntp: float = 1.0,
                   want_diag: bool = False):
    """One optimisation step -> (loss, info).

    loss = lam_ntp * CE_ntp + lam_fact * CE_fact
      CE_ntp: 8 frozen 256-token windows (2,048 targets).
              e10b-cond-*: PLAIN forward (no memory tokens; the trained plain LM path).
              e10b-posfix / e10b-dropout: each window preceded by K=8 memory tokens written
              from the up-to-768 preceding stream tokens at the dedicated memory positions;
              dropout nulls p=0.5 of the windows (K zero vectors) deterministically by step.
      CE_fact: 2 frozen early-fact tasks (4-way candidate CE at the last query token); ALL
              four arms use the memory path on the query (A -> K memory tokens -> Q);
              shuffled conditional arm writes from the other task's A (roll by 1).
    """
    spec = ARM_SPECS[arm]
    kind, mode = spec["kind"], spec["mode"]
    shuffled = (mode == "shuffled")
    info = {}
    # ---------------- NTP: 8 frozen windows
    offs = [int(win_row[j][0]) for j in range(NTP_SLOTS)]
    bids = [int(win_row[j][1]) for j in range(NTP_SLOTS)]
    xs = np.stack([np.asarray(mm[o:o + CTX], dtype=np.int64) for o in offs])
    ys = np.stack([np.asarray(mm[o + 1:o + CTX + 1], dtype=np.int64) for o in offs])
    x = torch.from_numpy(xs).to(device)
    y = torch.from_numpy(ys).to(device)
    st = None
    if kind == "cond":
        # PLAIN LM path: no memory tokens, no mem_pos — the trained plain language path
        logits_ntp, _h, _st, _ls = model.forward_chunk(x, state=None)
        info["ntp_memory_applied"] = 0
        info["mem_ntp_norm"] = 0.0     # NTP path is plain by design (no memory tokens)
    else:
        prevs = []
        for j in range(NTP_SLOTS):
            ps = max(int(book_start.get(bids[j], 0)), offs[j] - MEM_CTX)
            prevs.append(np.asarray(mm[ps:offs[j]], dtype=np.int64).tolist())
        if shuffled:
            prevs = prevs[1:] + prevs[:1]
        mem_ntp = write_memory(model, bank, prevs)                      # [8,K,d]
        drop_mask = None
        if float(spec.get("dropout_p", 0.0)) > 0.0:
            drop_mask = ntp_dropout_mask(step)
            keep = torch.as_tensor(~drop_mask, dtype=torch.bool, device=device)
            mem_ntp = mem_ntp * keep.view(-1, 1, 1).to(mem_ntp.dtype)
            info["ntp_drop_frac"] = float(drop_mask.mean())
            info["ntp_n_dropped"] = int(drop_mask.sum())
            info["ntp_memory_applied"] = int((~drop_mask).sum())
        else:
            info["ntp_memory_applied"] = NTP_SLOTS
        q_lens_ntp = torch.full((NTP_SLOTS,), CTX, dtype=torch.long, device=device)
        if want_diag:
            lg, st = forward_with_memory(model, mem_ntp, x, q_lens_ntp, want_attn=True)
        else:
            lg, st = forward_with_memory(model, mem_ntp, x, q_lens_ntp, want_attn=False), None
        logits_ntp = lg[:, K_TOKENS:K_TOKENS + CTX]
    ce_ntp = F.cross_entropy(logits_ntp.float().reshape(-1, VOCAB), y.reshape(-1))
    info["ce_ntp"] = float(ce_ntp.detach())

    # ---------------- early-fact batch: 2 frozen tasks (synthetic + natural)
    a_list = [t["a_ids"] for t in tasks]
    q_list = [t["q_ids"] for t in tasks]
    cands = torch.tensor([t["cand_ids"] for t in tasks], dtype=torch.long, device=device)
    ans = torch.tensor([t["answer"] for t in tasks], dtype=torch.long, device=device)
    Q, q_lens = _pad_q(q_list, device)
    ar = torch.arange(len(tasks), device=device)
    a_use = ([a_list[1], a_list[0]] if shuffled and len(a_list) == 2 else a_list)
    mem = write_memory(model, bank, a_use)                              # [B,K,d]
    if want_diag:
        lg_f, st_f = forward_with_memory(model, mem, Q, q_lens, want_attn=True)
    else:
        lg_f, st_f = forward_with_memory(model, mem, Q, q_lens, want_attn=False), None
    ql = lg_f[ar, K_TOKENS + q_lens - 1]
    cl = ql.gather(1, cands)
    ce_fact = F.cross_entropy(cl.float(), ans)
    info["ce_fact"] = float(ce_fact.detach())
    loss = lam_ntp * ce_ntp + lam_fact * ce_fact
    info["loss"] = float(loss.detach())

    if want_diag:
        md = mem.detach().float()                                       # [B,K,d]
        norms = md.pow(2).sum(-1).sqrt()                                # [B,K]
        info["mem_norm"] = float(norms.mean())
        info["mem_norm_max"] = float(norms.max())
        unit = md / norms.unsqueeze(-1).clamp_min(1e-8)
        cos = unit @ unit.transpose(1, 2)                               # [B,K,K]
        off = ~torch.eye(K_TOKENS, dtype=torch.bool, device=device)
        info["mem_pair_cos"] = float(cos[:, off].mean())
        if md.shape[0] >= 2:
            info["mem_task_diff"] = float((md[0] - md[1]).norm(dim=-1).mean())
        for li, s in enumerate(st_f or []):
            info[f"attn_mass_mem_last_L{li}"] = float(s["last"].mean())
            info[f"attn_mass_mem_qmean_L{li}"] = float(s["qmean"].mean())
        if kind == "memtoken":
            nt = mem_ntp.detach().float()
            nt_norm = nt.pow(2).sum(-1).sqrt()
            info["mem_ntp_norm"] = float(nt_norm.mean())
            info["mem_ntp_window_diff"] = float((nt_norm - nt_norm.mean()).abs().mean())
            if st:
                for li, s in enumerate(st):
                    info[f"attn_mass_mem_ntp_last_L{li}"] = float(s["last"].mean())
        else:
            info["mem_ntp_norm"] = 0.0     # NTP path is plain by design (no memory tokens)
    return loss, info


def save_ckpt_e10c(path, model, bank, opt, state, cfg):
    ck = {"config": cfg, "model": model.state_dict(),
          "bank": (bank.state_dict() if bank is not None else None),
          "bank_config": ({"class": "memory_tokens.MemoryTokenBank", "d_model": int(cfg["d_model"]),
                           "n_tokens": K_TOKENS, "rank": BANK_RANK, "max_pos": BANK_MAX_POS}
                          if bank is not None else None),
          "mem_pos": True,
          "opt": opt.state_dict() if opt is not None else None, "state": state,
          "saved": now_utc()}
    tmp = Path(str(path) + ".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


def load_model_from_ckpt(ckpt_path, device=None, eval_mode=True):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if not ck.get("mem_pos", False):
        raise RuntimeError(f"{ckpt_path}: checkpoint is not an E10b checkpoint (no mem_pos)")
    model = MemPosTwoLLM(cfg)
    model.load_state_dict(ck["model"])
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    bank = None
    if ck.get("bank") is not None:
        bc = ck.get("bank_config") or {}
        bank = MemoryTokenBank(int(bc.get("d_model", cfg["d_model"])),
                               n_tokens=int(bc.get("n_tokens", K_TOKENS)),
                               rank=int(bc.get("rank", BANK_RANK)),
                               max_pos=int(bc.get("max_pos", BANK_MAX_POS)))
        bank.load_state_dict(ck["bank"])
    if device is not None:
        model = model.to(device)
        if bank is not None:
            bank = bank.to(device)
    if eval_mode:
        model.eval()
        if bank is not None:
            bank.eval()
    return model, bank, cfg, ck


# ===================================================================== train
def train_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    spec = ARM_SPECS[arm]
    kind, mode = spec["kind"], spec["mode"]
    budget = args.budget or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    if budget == FULL:
        check_full_snapshot()
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else train_dir(budget, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(SEED)
    win = p8.load_windows()
    plan = e10.load_train_plan()
    boundaries = _read_json(p8.BOUNDARIES_PATH)["boundaries"]
    book_start = {int(b["book_id"]): int(b["tok_start"]) for b in boundaries}
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    model, bank, cfg = build_model(arm, tiny=bool(getattr(args, "tiny", False)), seed=SEED,
                                   device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    params = list(model.parameters()) + list(bank.parameters())
    n_params = int(sum(p.numel() for p in params))
    n_added = int(analytic_param_breakdown(arm, tiny=bool(getattr(args, "tiny", False)))["added_vs_plain"])
    opt = torch.optim.AdamW(params, lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
    target_steps = int(args.max_steps) if getattr(args, "max_steps", None) else int(bspec["steps"])
    warmup = int(min(bspec["warmup"], max(1, target_steps // 10))) if budget == FAST else int(bspec["warmup"])
    if target_steps < int(bspec["steps"]):
        warmup = int(min(bspec["warmup"], max(1, target_steps // 10)))
    log_every = int(args.log_every if getattr(args, "log_every", None) is not None else bspec["log_every"])
    val_every = int(args.val_every if getattr(args, "val_every", None) is not None else bspec["val_every"])
    ckpt_every = int(bspec["ckpt_every"])
    state = {"arm": arm, "budget": budget, "step": 0, "target_steps": target_steps,
             "warmup": warmup, "completed": False, "history": [], "train_seconds": 0.0,
             "tokens_seen": 0, "seed": SEED, "tokens_per_step": TOKENS_PER_STEP,
             "n_params": n_params, "n_added_params": n_added, "card_e10c": CARD,
             "kind": kind, "mode": mode, "ntp_memory": bool(spec["ntp_memory"]),
             "dropout_p": float(spec["dropout_p"]), "lam_fact": LAM_FACT, "from_scratch": True,
             "init": "random (seed_all(SEED) before MemPosTwoLLM construction; bank created "
                     "after the model)"}
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "train_log.jsonl"
    if args.resume and ckpt_path.exists():
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("bank") is not None:
            bank.load_state_dict(ck["bank"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        target_steps = int(state["target_steps"])
        warmup = int(state.get("warmup", warmup))
        print(f"[e10c-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps(_jsonable({
        "arm": arm, "budget": budget, "budget_spec": bspec, "config": cfg,
        "params": n_params, "added_params": n_added, "param_breakdown": analytic_param_breakdown(arm),
        "flops_per_token": flops_per_token(arm), "interface": interface_spec(),
        "seed": SEED, "steps": target_steps, "warmup": warmup,
        "tokens_per_step": TOKENS_PER_STEP, "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD, "lam_fact": LAM_FACT,
        "dropout_p": float(spec["dropout_p"]), "from_scratch": True, "device": str(device),
        "started": now_utc()}), indent=1), encoding="utf-8")
    print(f"[e10c-train] arm={arm} budget={budget} kind={kind} mode={mode} "
          f"ntp_memory={spec['ntp_memory']} dropout_p={spec['dropout_p']} params={n_params} "
          f"added={n_added} steps={target_steps} warmup={warmup} device={device}", flush=True)
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    val_starts = p8.val_starts_grid(len(val_mm))
    steps_data = win["steps_data"]
    t0 = time.time()
    run_t0 = t0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        lr = m2.lr_at_step_2l(s, target_steps, warmup) if not getattr(args, "tiny", False) else p8.LR
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        want_diag = bool((state["step"] + 1) % log_every == 0 or state["step"] == 0)
        tasks = e10.train_tasks_for_step(plan, s)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            loss, info = e10c_step_loss(model, bank, mm, steps_data[s % len(steps_data)], book_start,
                                        tasks, device, arm, step=s, lam_fact=LAM_FACT,
                                        want_diag=want_diag)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["loss"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if state["step"] % log_every == 0 or state["step"] == 1 or state["step"] == state["target_steps"]:
            rec = {"step": state["step"], "lr": round(lr, 8),
                   "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1),
                   **info}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(_jsonable(rec)) + "\n")
            extra = ""
            if "ntp_drop_frac" in info:
                extra = f" drop={info['ntp_drop_frac']:.2f}"
            print(f"[e10c-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"loss={info['loss']:.4f} ntp={info['ce_ntp']:.4f} fact={info['ce_fact']:.4f}"
                  f"{extra} lr={lr:.2e} ({rec['elapsed_s']}s)", flush=True)
            del info
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            ev = p8.eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev,
                   "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(_jsonable(rec)) + "\n")
            print(f"[e10c-val] {arm} step={state['step']} val_nll={ev['val_nll']:.4f} "
                  f"top1={ev['val_top1']:.4f}", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            save_ckpt_e10c(ckpt_path, model, bank, opt, state, cfg)
            t0 = time.time()
            print(f"[e10c-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    save_ckpt_e10c(ckpt_path, model, bank, opt,
                   state if not state["completed"] else {**state, "opt_saved": False}, cfg)
    peak_mib = (float(torch.cuda.max_memory_allocated()) / 1048576.0) if device.type == "cuda" else None
    out = {
        "created_utc": now_utc(), "card_e10c": CARD, "arm": arm, "budget": budget,
        "kind": kind, "mode": mode, "ntp_memory": bool(spec["ntp_memory"]),
        "dropout_p": float(spec["dropout_p"]), "budget_spec": bspec, "config": cfg,
        "completed": bool(state["completed"]), "step": int(state["step"]),
        "target_steps": int(state["target_steps"]), "warmup": int(warmup),
        "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "peak_vram_mib": None if peak_mib is None else round(peak_mib, 1),
        "n_params": n_params, "n_added_params": n_added,
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "seed": SEED, "lam_fact": LAM_FACT, "lr": p8.LR, "lr_min": p8.LR_MIN,
        "from_scratch": True, "history": state["history"], "ckpt_sha256": sha_or_none(ckpt_path),
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN),
        "windows_sha256": sha_or_none(p8.WINDOWS_PATH),
        "plan_npz_sha256": sha_or_none(PLAN_NPZ),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    (out_dir / "train.json").write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[e10c-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"peak_mb={out['peak_vram_mib']} wrote {out_dir / 'train.json'}", flush=True)
    del model, bank, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ===================================================================== val
def _val_mem_nll(model, bank, val_mm, starts, device, batch=8):
    """Diagnostic with-memory val NLL (always-on arms): memory from the preceding up-to-768
    val.bin tokens at the dedicated memory positions."""
    model.eval()
    nll = ok = n = 0
    amp = device.type == "cuda"
    with torch.inference_mode():
        for i in range(0, len(starts), int(batch)):
            ss = [int(s) for s in starts[i:i + int(batch)]]
            xs = np.stack([np.asarray(val_mm[s:s + CTX], dtype=np.int64) for s in ss])
            ys = np.stack([np.asarray(val_mm[s + 1:s + CTX + 1], dtype=np.int64) for s in ss])
            prevs = [np.asarray(val_mm[max(0, s - MEM_CTX):s], dtype=np.int64).tolist() for s in ss]
            x = torch.from_numpy(xs).to(device)
            y = torch.from_numpy(ys).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                mem = write_memory(model, bank, prevs)
                lg = forward_with_memory(model, mem, x,
                                         torch.full((len(ss),), CTX, dtype=torch.long, device=device))
            lf = lg[:, K_TOKENS:K_TOKENS + CTX].float()
            nll += float(F.cross_entropy(lf.reshape(-1, lf.size(-1)), y.reshape(-1), reduction="sum"))
            ok += int((lf.argmax(-1) == y).sum())
            n += int(y.numel())
    return {"val_nll_mem": nll / max(n, 1), "val_top1_mem": ok / max(n, 1), "n_tokens": int(n)}


def val_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    vd = val_dir(budget)
    vd.mkdir(parents=True, exist_ok=True)
    out_path = vd / f"val_{arm}.json"
    if out_path.exists() and not args.force:
        print(f"[e10c-val] exists, skipping {out_path}", flush=True)
        return _read_json(out_path)
    ckpt_path = Path(args.ckpt) if getattr(args, "ckpt", None) else (train_dir(budget, arm) / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = p8.device_of(args.device)
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    model, bank, cfg, ck = load_model_from_ckpt(ckpt_path, device=device, eval_mode=True)
    val_mm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    starts = p8.val_starts_grid(len(val_mm))
    t0 = time.time()
    ev = p8.eval_val_nll(model, val_mm, starts, device)      # trunk-only plain (memory off)
    bpt = float(_read_json(p8.CORPUS_META).get("bytes_per_token", 3.705))
    spec = ARM_SPECS[arm]
    out = {"schema": "plastic_8k_2l_e10c_val_v1", "created_utc": now_utc(), "card_e10c": CARD,
           "arm": arm, "budget": budget, "kind": spec["kind"], "mode": spec["mode"],
           "ntp_memory": bool(spec["ntp_memory"]), "dropout_p": float(spec["dropout_p"]),
           "lam_fact": LAM_FACT, "step": int(ck["state"].get("step", -1)),
           "checkpoint_sha256": sha_or_none(ckpt_path),
           "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
           "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
           "val_eval_batches": p8.VAL_EVAL_BATCHES, "val_batch": p8.VAL_BATCH, "val_ctx": CTX,
           "val_bin_sha256": sha_or_none(p8.VAL_BIN), "elapsed_s": round(time.time() - t0, 1),
           "evidence_label": EVIDENCE_LABEL[budget],
           "note": "val_nll = trunk-only plain single-chunk forward (memory off) on the fixed "
                   "960-window val grid for every arm (same convention as E8/E10)"}
    if spec["ntp_memory"]:
        mv = _val_mem_nll(model, bank, val_mm, starts, device)
        out.update({"val_nll_mem": round(mv["val_nll_mem"], 6),
                    "val_top1_mem": round(mv["val_top1_mem"], 5),
                    "val_bpb_mem": round(mv["val_nll_mem"] / math.log(2) / bpt, 5),
                    "note_mem": "diagnostic with-memory val NLL: memory from the preceding "
                                "up-to-768 val.bin tokens at the dedicated memory positions",
                    "elapsed_s": round(time.time() - t0, 1)})
    out_path.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[e10c-val] {arm} [{budget}] val_nll={out['val_nll']:.5f} bpb={out['val_bpb']:.4f}"
          + (f" val_nll_mem={out['val_nll_mem']:.5f}" if "val_nll_mem" in out else "")
          + f" ({out['elapsed_s']}s)", flush=True)
    return out


# ===================================================================== frozen-ruler eval
def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def ruler_mode_for(arm: str, plug):
    """Map (arm, plug) -> scorer mode ('plain'|'mem'|'shuffled')."""
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown E10c arm {arm}")
    if plug is not None and plug not in RULER_PLUGS.get(arm, ()):
        raise ValueError(f"plug {plug} not registered for arm {arm}")
    if plug is not None:
        return RULER_PLUG_MODE[plug]
    return RULER_MODE_STD[arm]


class E10cRulerScorer:
    """Chunked streaming scorer with the E10b memory interface (dedicated memory positions).

    mode 'plain'    : plain chunk forwards (memory off) — identical to p8.StreamScorer
    mode 'mem'      : chunk with a > 0 is preceded by K memory tokens written from
                      ids[max(0, a-MEM_CTX):a] of the same sequence, at the dedicated
                      memory positions; chunk a == 0 is a plain forward
    mode 'shuffled' : same, but the memory source is the next sequence of the same family
    Attention mass on the K memory token key positions is accumulated in `attn_acc`.
    """

    def __init__(self, model, bank, device, mode="plain", use_amp=True):
        self.model = model
        self.bank = bank
        self.device = device
        self.mode = mode
        self.use_amp = bool(use_amp) and device.type == "cuda"
        self.attn_acc = []
        self._prompt_cache = {}

    @torch.inference_mode()
    def chunk_logits(self, ids_chunk, prev_ids=None):
        """-> float32 logits [T, V] for the chunk tokens (query positions 0..T-1 as plain)."""
        x = torch.tensor([[int(t) for t in ids_chunk]], dtype=torch.long, device=self.device)
        T = int(x.shape[1])
        if self.mode in ("mem", "shuffled") and prev_ids is not None and len(prev_ids) > 0:
            if self.bank is None:
                raise RuntimeError("memory mode requires a bank")
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                enabled=self.use_amp):
                mem = write_memory(self.model, self.bank, [[int(t) for t in prev_ids]])
                lg, st = forward_with_memory(self.model, mem, x,
                                             torch.tensor([T], dtype=torch.long, device=self.device),
                                             want_attn=True)
            for s in st:
                self.attn_acc.append(float(s["last"].mean()))
            return lg[0, K_TOKENS:K_TOKENS + T].float()
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                            enabled=self.use_amp):
            logits, _h, _st, _ls = self.model.forward_chunk(x, state=None)
        return logits[0].float()

    @torch.inference_mode()
    def logprobs_at(self, ids_list, positions, shuffle_ids=None):
        positions = [int(p) for p in positions]
        if not positions:
            return []
        N = len(ids_list)
        for p in positions:
            if p < 0 or p >= N:
                raise ValueError(f"position {p} out of range for sequence len {N}")
        chunks = p8.end_aligned_chunks(N, CTX)
        out = {}
        for ci, (a, b) in enumerate(chunks):
            ps = [p for p in positions if a <= p < b]
            if not ps:
                continue
            prev = None
            if a > 0 and self.mode in ("mem", "shuffled"):
                src = shuffle_ids if (self.mode == "shuffled" and shuffle_ids is not None) else ids_list
                seg = src[max(0, a - MEM_CTX):a] if a <= len(src) else src[max(0, len(src) - MEM_CTX):len(src)]
                if len(seg) > 0:
                    prev = [int(t) for t in seg]
            lg = self.chunk_logits(ids_list[a:b], prev)
            lp = torch.log_softmax(lg, dim=-1).cpu().numpy()
            for p in ps:
                out[p] = lp[p - a]
        return [out[p] for p in positions]

    def score_span(self, pid, aid, shuffle_ids=None):
        pid = [int(x) for x in pid]
        aid = [int(x) for x in aid]
        seq = pid + aid[:-1]
        positions = [len(pid) - 1 + i for i in range(len(aid))]
        lps = self.logprobs_at(seq, positions, shuffle_ids=shuffle_ids)
        nll = 0.0
        am = []
        for lp, t in zip(lps, aid):
            nll += -float(lp[t])
            am.append(int(np.argmax(lp)))
        first_ok = bool(am and am[0] == aid[0])
        exact = bool(len(am) == len(aid) and all(a == b for a, b in zip(am, aid)))
        return {"nll": float(nll), "n_tokens": len(aid),
                "nll_per_token": float(nll / max(len(aid), 1)),
                "first_token_top1": int(first_ok), "span_exact_top1": int(exact),
                "pred_id": int(am[0]) if am else None}

    def prompt_last_logp(self, pid):
        key = tuple(int(x) for x in pid)
        if key not in self._prompt_cache:
            if len(self._prompt_cache) > 4000:
                self._prompt_cache.clear()
            self._prompt_cache[key] = self.logprobs_at(pid, [len(pid) - 1])[0]
        return self._prompt_cache[key]

    def score_candidates(self, pid, cand_ids):
        pid = [int(x) for x in pid]
        pl = self.prompt_last_logp(pid)
        rows = []
        for cid in cand_ids:
            cid = [int(x) for x in cid]
            if len(cid) == 1:
                nll = -float(pl[cid[0]])
            else:
                lps = self.logprobs_at(pid + cid[:-1], [len(pid) - 1 + i for i in range(len(cid))])
                nll = -sum(float(lp[t]) for lp, t in zip(lps, cid))
            rows.append({"nll": float(nll), "n": len(cid), "nll_per_token": float(nll / len(cid))})
        best = min(range(len(rows)), key=lambda j: rows[j]["nll_per_token"])
        return rows, best


def eval_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    mode = ruler_mode_for(arm, plug)
    if args.budget == FULL:
        check_full_snapshot()
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[e10c-eval] exists, skipping {out_path}", flush=True)
        return _read_json(out_path)
    ckpt_path = Path(args.ckpt) if getattr(args, "ckpt", None) else (train_dir(budget, arm) / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = p8.device_of(args.device)
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    model, bank, cfg, ck = load_model_from_ckpt(ckpt_path, device=device, eval_mode=True)
    if mode != "plain" and bank is None:
        raise RuntimeError("memory mode requires a bank")
    tasks, meta, by_fam, tsha = p8.load_dev_tasks()
    scorer = E10cRulerScorer(model, bank, device, mode=mode, use_amp=not bool(args.no_amp))
    t0 = time.time()
    fams = {}
    attn = {}
    for fam in p8.FAMILIES:
        scorer.attn_acc = []
        sh = e10._shuffle_sources(by_fam[fam], fam) if mode == "shuffled" else None
        fams[fam] = e10.eval_family_e10(scorer, by_fam[fam], fam, shuffle_sources=sh)
        attn[fam] = {"n_memory_chunks": int(len(scorer.attn_acc)),
                     "attn_mass_on_memory_mean": (round(float(np.mean(scorer.attn_acc)), 6)
                                                  if scorer.attn_acc else None)}
        print(f"[e10c-eval] {arm}{'@' + plug if plug else ''} [{budget}] {fam}: "
              f"{fams[fam]['summary']} ({fams[fam]['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e10c_eval_v1", "created_utc": now_utc(), "card_e10c": CARD,
        "arm": arm, "budget": budget, "plug": plug, "mode": mode,
        "standard_mode": RULER_MODE_STD[arm],
        "mode_description": (RULER_PLUG_DESC[plug] if plug else RULER_MODE_DESC[mode]),
        "config": cfg, "params": int(model.num_params() + (bank.num_params() if bank is not None else 0)),
        "added_params": int(analytic_param_breakdown(arm)["added_vs_plain"]),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "checkpoint": _rel(ckpt_path), "checkpoint_sha256": sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)), "lam_fact": LAM_FACT,
        "tasks_sha256": tsha, "dev_meta_schema": meta["schema"],
        "families": fams, "attn_mass_on_memory": attn,
        "elapsed_s": round(time.time() - t0, 1), "device": str(device),
        "amp": not bool(args.no_amp) and device.type == "cuda",
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[e10c-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


# ===================================================================== early-fact suite eval
@torch.inference_mode()
def _fact_eval_suite(model, bank, tasks, mode, arm, device, tok, mm_val, amp=True):
    """Evaluate one suite in one mode -> dict(rows, summary, diagnostics).

    modes: memory | learned | shuffled_eval | memoff  (memory at dedicated positions)
    'learned' for the shuffled conditional arm = memory written from the NEXT task's A.
    """
    B = len(tasks)
    a_ids_all = [t["a_ids"] for t in tasks]
    if mode == "shuffled_eval" or (mode == "learned" and arm == SHUFFLED):
        a_use = [a_ids_all[(i + 1) % B] for i in range(B)]
    else:
        a_use = a_ids_all
    rows = []
    diag = {"attn_last_L0": [], "attn_last_L1": [], "attn_qmean_L0": [], "attn_qmean_L1": [],
            "mem_norm": [], "mem_pair_cos": [], "mem_consec_diff": []}
    bs = 32
    mem_mode = mode != "memoff"
    for i0 in range(0, B, bs):
        ts = tasks[i0:i0 + bs]
        n = len(ts)
        q_list = [t["q_ids"] for t in ts]
        Q, q_lens = _pad_q(q_list, device)
        cands = torch.tensor([t["cand_ids"] for t in ts], dtype=torch.long, device=device)
        ans = torch.tensor([t["answer"] for t in ts], dtype=torch.long, device=device)
        ar = torch.arange(n, device=device)
        if mem_mode:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                mem = write_memory(model, bank, [a_use[i0 + k] for k in range(n)])
                lg, st = forward_with_memory(model, mem, Q, q_lens, want_attn=True)
            ql = lg[ar, K_TOKENS + q_lens - 1]
            md = mem.detach().float()
            norms = md.pow(2).sum(-1).sqrt()
            unit = md / norms.unsqueeze(-1).clamp_min(1e-8)
            cos = unit @ unit.transpose(1, 2)
            off = ~torch.eye(K_TOKENS, dtype=torch.bool, device=device)
            for k in range(n):
                diag["mem_norm"].append(float(norms[k].mean()))
                diag["mem_pair_cos"].append(float(cos[k][off].mean()))
                if k + 1 < n:
                    diag["mem_consec_diff"].append(float((md[k] - md[k + 1]).norm(dim=-1).mean()))
            for li, s in enumerate(st):
                diag[f"attn_last_L{li}"].extend([float(x) for x in s["last"]])
                diag[f"attn_qmean_L{li}"].extend([float(x) for x in s["qmean"]])
        else:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                ql = plain_query_logits(model, Q, q_lens)
        cl = ql.gather(1, cands)
        pred, corr, nll = e10._cand_logits_stats(cl, ans)
        for k, t in enumerate(ts):
            rows.append({"id": t["id"], "split": t["split"], "kind": t["kind"],
                         "cluster": str(t["cluster"]), "book": str(t["cluster"]),
                         "correct": int(corr[k]), "nll_cand": float(nll[k]),
                         "pred": int(pred[k]), "answer": int(t["answer"]),
                         "gold": t["gold"]})
    return {"rows": rows, "summary": e10._fact_summary(rows), "diagnostics": e10._diag_summary(diag)}


def fact_eval_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    if budget == FULL:
        check_full_snapshot()
    modes = (args.mode,) if args.mode else FACT_MODES[arm]
    for mode in modes:
        if mode not in FACT_MODES[arm]:
            raise ValueError(f"mode {mode} not registered for arm {arm}")
    ckpt_path = Path(args.ckpt) if getattr(args, "ckpt", None) else (train_dir(budget, arm) / "ckpt.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
    device = p8.device_of(args.device)
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        raise RuntimeError(f"{arm} training not completed at step {ck['state'].get('step')}")
    fd = fact_dir(budget)
    fd.mkdir(parents=True, exist_ok=True)
    todo = [m for m in modes if not ((fd / f"fact_{arm}_{m}.json").exists() and not args.force)]
    if not todo:
        print(f"[e10c-fact] all modes exist for {arm}, skipping", flush=True)
        return None
    model, bank, cfg, ck = load_model_from_ckpt(ckpt_path, device=device, eval_mode=True)
    tok = e10.tokenizer()
    mm_val = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    suites = {s: e10.load_suite(s) for s in ("val", "test")}
    results = {}
    for mode in todo:
        t0 = time.time()
        out = {"schema": "plastic_8k_2l_e10c_fact_eval_v1", "created_utc": now_utc(),
               "card_e10c": CARD, "arm": arm, "budget": budget, "mode": mode,
               "mode_description": FACT_MODE_DESC[mode], "lam_fact": LAM_FACT,
               "checkpoint_sha256": sha_or_none(ckpt_path),
               "train_step": int(ck["state"].get("step", -1)),
               "params": int(model.num_params() + (bank.num_params() if bank is not None else 0)),
               "added_params": int(analytic_param_breakdown(arm)["added_vs_plain"]),
               "suites": {}, "evidence_label": EVIDENCE_LABEL[budget]}
        for suite in ("val", "test"):
            ev = _fact_eval_suite(model, bank, suites[suite], mode, arm, device, tok, mm_val,
                                  amp=not bool(args.no_amp))
            out["suites"][suite] = ev
            print(f"[e10c-fact] {arm} [{budget}] {mode} {suite}: {ev['summary']} "
                  f"({time.time() - t0:.1f}s)", flush=True)
        out["elapsed_s"] = round(time.time() - t0, 1)
        p = fd / f"fact_{arm}_{mode}.json"
        p.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
        print(f"[e10c-fact] wrote {p}", flush=True)
        results[mode] = out
    return results


# ===================================================================== summarize helpers
def _fams_rows(ev, fam):
    return ev["families"][fam]["rows"]


def _per_book_from_rows(rows):
    d = defaultdict(lambda: {"n": 0, "k": 0})
    for r in rows:
        b = str(r.get("book", r.get("cluster", "all")))
        d[b]["n"] += 1
        d[b]["k"] += int(r.get("correct", 0))
    return {k: dict(v) for k, v in d.items()}


def _lchoose(n, k):
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_two_sided(a, b, c, d):
    """Exact two-sided Fisher test on [[a, b], [c, d]] (unpaired pooled counts)."""
    a, b, c, d = int(a), int(b), int(c), int(d)
    n = a + b + c + d
    r1, c1 = a + b, a + c
    if n <= 0:
        return 1.0

    def lp(x):
        return _lchoose(r1, x) + _lchoose(n - r1, c1 - x) - _lchoose(n, c1)

    lo = max(0, c1 - (n - r1))
    hi = min(r1, c1)
    obs = lp(a)
    tot = 0.0
    for x in range(lo, hi + 1):
        v = lp(x)
        if v <= obs + 1e-9:
            tot += math.exp(v)
    return float(min(1.0, tot))


def _cluster_boot_counts(ka, kb, n, n_boot=N_BOOT, seed=1234):
    """Per-book cluster bootstrap 95% CI (pp) on the pooled top-1 difference.

    Resamples the G clusters (books) with replacement (random.Random(seed), the
    stats_conventions convention) and computes sum(k_a - k_b)/sum(n) over the resample.
    Used for comparisons against read-only E10 refs whose per-task rows are unavailable
    (only the E10 results JSON per-book counts exist).
    """
    cls = sorted(n)
    G = len(cls)
    rng = random.Random(seed)
    boots = []
    for _ in range(int(n_boot)):
        samp = [cls[rng.randrange(G)] for _ in range(G)]
        tot = 0.0
        nt = 0
        for c in samp:
            tot += float(ka[c]) - float(kb[c])
            nt += int(n[c])
        boots.append(tot / nt if nt else 0.0)
    boots.sort()

    def pct(v, q):
        pos = q * (len(v) - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        return v[lo] if lo == hi else v[lo] * (hi - pos) + v[hi] * (pos - lo)

    return [round(100 * pct(boots, .025), 3), round(100 * pct(boots, .975), 3)]


_E10_FULL_CACHE = {}


def _e10_full():
    if "d" not in _E10_FULL_CACHE:
        if not E10_FULL_RESULTS.exists():
            raise FileNotFoundError(f"missing read-only E10 full results {E10_FULL_RESULTS}")
        _E10_FULL_CACHE["d"] = _read_json(E10_FULL_RESULTS)
    return _E10_FULL_CACHE["d"]


def _e10_ref_fact_per_book(ref_arm, ref_mode, suite="test", split=None):
    """Read-only E10 ref per-book correct counts recovered from the E10 results JSON
    (per_book.b_k / n of the E10 comparison against that ref arm/mode)."""
    key = E10_FACT_REF_KEY[(ref_arm, ref_mode)]
    d = _e10_full()
    if suite == "val":
        blk = d["fact_val_diagnostic"]["comparisons"][key]["top1"]
    elif split is None:
        blk = d["fact_family"]["comparisons"][key]["top1"]
    else:
        blk = d["fact_split_secondary"]["splits"][split][key]["top1"]
    pb = blk["per_book"]
    return {str(cl): {"n": int(rec["n"]), "k": int(rec["b_k"])} for cl, rec in pb.items()}


def _e10_ref_recall_per_book(ref_arm):
    key = E10_RECALL_REF_KEY[ref_arm]
    pb = _e10_full()["recall_family_secondary"]["comparisons"][key]["top1"]["per_book"]
    return {str(cl): {"n": int(rec["n"]), "k": int(rec["b_k"])} for cl, rec in pb.items()}


def _e10_ref_lang(budget, ref_arm):
    """Read-only E10 reference language summaries (+ per-task rows at fast if present)."""
    if budget == FAST:
        p = E10_FAST_EVAL_DIR / f"eval_{ref_arm}.json"
        if p.exists():
            ev = _read_json(p)
            return {"summaries": {fam: ev["families"][fam]["summary"] for fam in p8.FAMILIES},
                    "rows": {fam: ev["families"][fam]["rows"] for fam in p8.FAMILIES},
                    "source": _rel(p), "source_sha256": sha_or_none(p)}
    d = _e10_full()
    return {"summaries": d["arms"][ref_arm]["summaries"], "rows": None,
            "source": _rel(E10_FULL_RESULTS), "source_sha256": sha_or_none(E10_FULL_RESULTS)}


def _e8_recall_far_acc():
    if E8_FULL_RESULTS.exists():
        try:
            d = _read_json(E8_FULL_RESULTS)
            return d["arms"][E8_PLAIN_REF]["summaries"]["recall_far"]["acc"]
        except Exception:
            pass
    return 0.0819


def _e10_fast_fact_rows(ref_arm, ref_mode):
    """E10 fast per-task rows for a read-only ref (paired tests at fast budget)."""
    fn = E10_FAST_FACT_FILE.get((ref_arm, ref_mode))
    if not fn:
        return None
    p = E10_FAST_FACT_DIR / fn
    if not p.exists():
        return None
    d = _read_json(p)
    return {s: d["suites"][s]["rows"] for s in ("val", "test")}


def _fact_rows(fev, suite="test", split=None):
    rows = fev["suites"][suite]["rows"]
    if split is not None:
        rows = [r for r in rows if r["kind"] == split]
    return rows


def _fact_eval(budget, arm, mode):
    p = fact_dir(budget) / f"fact_{arm}_{mode}.json"
    if not p.exists():
        raise FileNotFoundError(f"missing early-fact eval {p}")
    return _read_json(p)


def _top1_pair(rows_a, rows_b):
    return sc.paired_primary_test(rows_a, rows_b, field="correct", cluster_key="book",
                                  n_boot=int(N_BOOT), seed=1234)


def _top1_vs_ref(rows_a, ref_pb=None, paired_rows=None):
    """Top-1 comparison vs a read-only E10 ref.

    paired_rows available (fast budget: E10 fast per-task rows present) -> full paired
    test (exact McNemar + task & book-cluster bootstrap CI).
    else -> per-book cluster bootstrap CI on the pooled diff (n_boot=4000, seed=1234)
    against the E10 per_book counts + exact two-sided Fisher on pooled counts; no task CI
    and no McNemar (E10 full per-task rows do not exist in the read-only artifacts).
    """
    if paired_rows is not None:
        pt = _top1_pair(rows_a, paired_rows)
        pt["paired_task_rows"] = True
        pt["fisher_exact_p"] = None
        pt["method"] = ("paired (exact two-sided McNemar + task & book-cluster bootstrap "
                        "95% CIs; E10 fast per-task reference rows available)")
        return pt
    pb_a = _per_book_from_rows(rows_a)
    cls_a, cls_b = sorted(pb_a), sorted(ref_pb)
    if cls_a != cls_b:
        raise RuntimeError(f"cluster support mismatch vs E10 ref: {len(cls_a)} vs {len(cls_b)}")
    for c in cls_b:
        if pb_a[c]["n"] != ref_pb[c]["n"]:
            raise RuntimeError(f"cluster n mismatch vs E10 ref at {c}: {pb_a[c]['n']} != {ref_pb[c]['n']}")
    n = {c: ref_pb[c]["n"] for c in cls_b}
    ka = {c: pb_a[c]["k"] for c in cls_b}
    kb = {c: ref_pb[c]["k"] for c in cls_b}
    N = sum(n.values())
    k_a, k_b = sum(ka.values()), sum(kb.values())
    ci = _cluster_boot_counts(ka, kb, n)
    p_f = fisher_two_sided(k_a, N - k_a, k_b, N - k_b)
    return {"n": int(N), "n_clusters": len(cls_b), "a_k": int(k_a), "a_acc": round(k_a / N, 4),
            "b_k": int(k_b), "b_acc": round(k_b / N, 4), "diff_k": int(k_a - k_b),
            "diff_pp": round(100.0 * (k_a - k_b) / N, 2),
            "discordant_b_a_only": None, "discordant_c_b_only": None,
            "mcnemar_exact_p": None, "fisher_exact_p": round(float(p_f), 6),
            "task_bootstrap_ci_pp": None, "cluster_bootstrap_pooled_ci_pp": ci,
            "cluster_bootstrap_macro_ci_pp": None, "cluster_signflip_exact_p": None,
            "per_book": {c: {"n": n[c], "a_k": ka[c], "b_k": kb[c]} for c in cls_b},
            "paired_task_rows": False,
            "method": ("per-book cluster bootstrap on the pooled top-1 diff (n_boot=4000, "
                       "seed=1234; E10 results-JSON per_book counts) + exact two-sided "
                       "Fisher on pooled counts; E10 ref per-task rows unavailable at full")}


def _fact_family_block(budget, comparisons, suite="test", split=None):
    out = {}
    ps = []
    keys = []
    for a, ma, b, mb, label, kind in comparisons:
        ra = _fact_rows(_fact_eval(budget, a, ma), suite, split)
        if kind == "paired":
            rb = _fact_rows(_fact_eval(budget, b, mb), suite, split)
            pt = _top1_pair(ra, rb)
            ct = p8.cont_pair_test(ra, rb, field="nll_cand", n_boot=int(N_BOOT))
            pval = pt["mcnemar_exact_p"]
            pt["paired_task_rows"] = True
            pt["fisher_exact_p"] = None
            pt["method"] = "paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs)"
        else:
            fr = _e10_fast_fact_rows(b, mb) if budget == FAST else None
            paired_rows = None
            if fr is not None:
                paired_rows = fr[suite]
                if split is not None:
                    paired_rows = [r for r in paired_rows if r["kind"] == split]
            if paired_rows is not None:
                pt = _top1_vs_ref(ra, paired_rows=paired_rows)
                ct = p8.cont_pair_test(ra, paired_rows, field="nll_cand", n_boot=int(N_BOOT))
            else:
                ref_pb = _e10_ref_fact_per_book(b, mb, suite=suite, split=split)
                pt = _top1_vs_ref(ra, ref_pb=ref_pb)
                ct = None
            pval = pt["mcnemar_exact_p"] if pt.get("paired_task_rows") else pt["fisher_exact_p"]
        key = f"{a}[{ma}]_vs_{b}[{mb}]"
        keys.append(key)
        out[key] = {"label": label, "a": a, "a_mode": ma, "b": b, "b_mode": mb, "kind": kind,
                    "top1": pt, "nll": ct}
        ps.append(float(pval))
    adjs = sc.holm(ps)
    for (a, ma, b, mb, label, kind), key, pa in zip(comparisons, keys, adjs):
        rec = out[key]
        pt = rec["top1"]
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        ci_task = pt.get("task_bootstrap_ci_pp")
        improving = pt["diff_pp"] > 0
        ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
        ci_task_excl = None if ci_task is None else ((ci_task[0] > 0) if improving else (ci_task[1] < 0))
        acc_a = pt["a_acc"]
        rec["holm_adjusted_p"] = round(float(pa), 6)
        rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
        rec["ci_task_excludes_zero"] = ci_task_excl
        rec["candidate_acc"] = acc_a
        rec["informative_floor"] = FACT_FLOOR
        rec["cleared_gain"] = bool(improving and ci_cl_excl and
                                   (ci_task_excl is not False) and
                                   float(pa) < 0.05 and acc_a >= FACT_FLOOR)
        rec["direction"] = "gain" if improving else ("loss" if pt["diff_pp"] < 0 else "tie")
    return out


_E10B_REF_CACHE = {}


def _e10b_ref_doc(budget):
    """Read-only E10b parent results JSON for the same budget (descriptive comparison)."""
    p = (E10B_FULL_RESULTS if budget == FULL else
         (E10B_FAST_RESULTS if E10B_FAST_RESULTS.exists() else E10B_FULL_RESULTS))
    if not p.exists():
        raise FileNotFoundError(f"missing read-only E10b parent results {p}")
    key = str(p)
    if key not in _E10B_REF_CACHE:
        _E10B_REF_CACHE[key] = _read_json(p)
    return _E10B_REF_CACHE[key], p


def _e10b_primary_per_book(budget):
    """E10b primary early-fact per-book counts (a_k of the primary's comparison block)."""
    d, _ = _e10b_ref_doc(budget)
    key = f"{PRIMARY}[memory]_vs_{E10_PLAIN_REF}[truncated]"
    blk = d["fact_family"]["comparisons"][key]["top1"]
    return {str(c): {"n": int(r["n"]), "k": int(r["a_k"])} for c, r in blk["per_book"].items()}


def _lm_vs_plain_one(evs_arm, budget, ref_lang_plain):
    bpb_a = evs_arm["families"]["lm_block"]["summary"]["bpb"]
    bpb_b = ref_lang_plain["summaries"]["lm_block"]["bpb"]
    rows_ref = ref_lang_plain["rows"].get("lm_block") if ref_lang_plain.get("rows") else None
    if rows_ref is not None:
        r = p8.cont_pair_test(_fams_rows(evs_arm, "lm_block"), rows_ref, field="bpb",
                              n_boot=int(N_BOOT))
        mean_diff, ci, task_ci, n_blocks, paired = (r["mean_diff"], r["cluster_bootstrap_ci"],
                                                    r["task_bootstrap_ci"], r["n"], True)
    else:
        mean_diff = round(float(bpb_a - float(bpb_b)), 6)
        ci = None
        task_ci = None
        n_blocks = int(evs_arm["families"]["lm_block"]["summary"]["n_blocks"])
        paired = False
    ni = bool(mean_diff <= LANG_NI_MARGIN_BPB and (ci is None or ci[1] <= LANG_NI_MARGIN_BPB))
    harm = bool(mean_diff > LANG_NI_MARGIN_BPB and (ci is None or ci[0] > 0.0))
    return {"mean_diff_bpb": mean_diff, "ci_block_bootstrap": ci, "task_bootstrap_ci": task_ci,
            "n_blocks": n_blocks, "ni_margin_bpb": LANG_NI_MARGIN_BPB,
            "diff": round(float(bpb_a - float(bpb_b)), 6), "bpb_a": bpb_a, "bpb_b": bpb_b,
            "paired_block_rows": bool(paired), "cleared_non_inferior": ni, "harm": harm,
            "method": ("paired 29-book block bootstrap + task bootstrap (E10 fast rows available)"
                       if paired else "point diff (E10 full per-book rows unavailable; E10 "
                                      "protocol point-only convention)")}


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    if budget not in BUDGETS:
        raise ValueError(f"unknown budget {budget}")
    bspec = budget_spec(budget)
    ed, vd, fd = evals_dir(budget), val_dir(budget), fact_dir(budget)
    evs = {}
    for arm in ARMS:
        p = ed / f"{eval_tag(arm)}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing eval {p}")
        evs[arm] = _read_json(p)
    plug_evs = {}
    for arm, plugs in RULER_PLUGS.items():
        for plug in plugs:
            p = ed / f"{eval_tag(arm, plug)}.json"
            if p.exists():
                plug_evs[(arm, plug)] = _read_json(p)
    meta = _read_json(p8.DEV_META)
    out_json, out_md = results_paths(budget)
    ref_lang = {r: _e10_ref_lang(budget, r) for r in (E10_PLAIN_REF, E10_PARAM_PLAIN_REF)}
    e10_plain_bpb = ref_lang[E10_PLAIN_REF]["summaries"]["lm_block"]["bpb"]
    res = {
        "schema": "plastic_8k_2l_e10c_results_v1", "created_utc": now_utc(), "card_e10c": CARD,
        "parent_e10b_card": PARENT_E10B_CARD,
        "parent_e10_card": PARENT_E10_CARD, "parent_e8_card": PARENT_E8_CARD,
        "parent_e8b_card": PARENT_E8B_CARD, "parent_2l_card": PARENT_2L_CARD,
        "replication": {"replication_seed": SEED, "parent_seed": BASE_SEED,
                        "parent_card": PARENT_E10B_CARD,
                        "parent_reading": E10B_READING,
                        "parent_full_results_sha256": sha_or_none(E10B_FULL_RESULTS),
                        "parent_fast_results_sha256": sha_or_none(E10B_FAST_RESULTS),
                        "role": ("independent-seed replication of the E10b "
                                 "SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE pilot at seed 20261225; "
                                 "identical arms/architecture/objective/data order rules/"
                                 "budget/frozen endpoints; only SEED and model initialization "
                                 "(plus the SEED-keyed dropout mask RNG) change")},
        "budget": budget, "budget_spec": bspec, "objective": OBJECTIVE_SPEC,
        "interface_spec": interface_spec(), "efficiency_spec": efficiency_spec(),
        "seed": SEED, "single_seed": True, "pre_registered": bool(budget == FULL),
        "evidence_label": EVIDENCE_LABEL[budget], "protocol": PROTOCOL,
        "dev_tasks_sha256": meta["tasks_sha256"], "dev_meta_schema": meta["schema"],
        "arms_in_summary": list(ARMS), "arms": {},
        "readonly_e10_refs": {
            "e10-plain": {"lm_block_bpb": e10_plain_bpb, "source": ref_lang[E10_PLAIN_REF]["source"],
                          "source_sha256": ref_lang[E10_PLAIN_REF]["source_sha256"],
                          "summaries": ref_lang[E10_PLAIN_REF]["summaries"]},
            "e10-param-plain": {"lm_block_bpb": ref_lang[E10_PARAM_PLAIN_REF]["summaries"]["lm_block"]["bpb"],
                                "source": ref_lang[E10_PARAM_PLAIN_REF]["source"],
                                "source_sha256": ref_lang[E10_PARAM_PLAIN_REF]["source_sha256"],
                                "summaries": ref_lang[E10_PARAM_PLAIN_REF]["summaries"]},
            "e8-p0-obj001": {"lm_block_bpb": E8_PLAIN_FULL_BPB, "recall_far_acc": _e8_recall_far_acc()},
        },
    }
    # ---- arms ----
    for arm in ARMS:
        ev = evs[arm]
        vp = vd / f"val_{arm}.json"
        tp = train_dir(budget, arm) / "train.json"
        tr = _read_json(tp) if tp.exists() else None
        sp = SMOKE_DIR / f"smoke_{arm}.json"
        sm = _read_json(sp) if sp.exists() else None
        fact_modes = {}
        for mode in FACT_MODES[arm]:
            fp = fact_dir(budget) / f"fact_{arm}_{mode}.json"
            if fp.exists():
                fe = _read_json(fp)
                fact_modes[mode] = {s: fe["suites"][s]["summary"] for s in ("val", "test")}
        hist = [h for h in (tr or {}).get("history", []) if "loss" in h]
        diag_tail = None
        if hist:
            tail_n = max(1, len(hist) // 4)
            keys = [k for k in hist[-1].keys() if k not in ("step", "lr", "elapsed_s", "tok_per_s")]
            diag_tail = {}
            for k in keys:
                vals = [h.get(k) for h in hist[-tail_n:] if h.get(k) is not None]
                if vals:
                    diag_tail[k] = round(float(np.mean(vals)), 6)
        res["arms"][arm] = {
            "role": ARM_SPECS[arm]["role"], "kind": ARM_SPECS[arm]["kind"],
            "mode": ARM_SPECS[arm]["mode"], "ntp_memory": bool(ARM_SPECS[arm]["ntp_memory"]),
            "dropout_p": float(ARM_SPECS[arm]["dropout_p"]),
            "standard_ruler_mode": ev.get("mode"),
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
                       "lam_fact": tr.get("lam_fact")} if tr else None),
            "val": (_read_json(vp) if vp.exists() else None),
            "smoke": ({"steady_step_s": sm.get("steady_step_s"),
                       "peak_vram_mb": sm.get("peak_vram_mb"),
                       "tokens_per_s": sm.get("tokens_per_s")} if sm else None),
            "summaries": {fam: ev["families"][fam]["summary"] for fam in p8.FAMILIES},
            "attn_mass_on_memory": ev.get("attn_mass_on_memory"),
            "fact_summaries": fact_modes,
            "train_diagnostics_tail": diag_tail,
            "eval_elapsed_s": ev.get("elapsed_s"),
            "objective_matches": bool(
                abs(float(ev.get("lam_fact", -1)) - LAM_FACT) < 1e-12 and
                (tr is None or abs(float(tr.get("lam_fact", -1)) - LAM_FACT) < 1e-12)),
        }

    # ---- primary early-fact family (test suite, Holm m=5) ----
    fact_fam = _fact_family_block(budget, FACT_COMPARISONS, suite="test")
    fact_sec = {}
    for split in ("synthetic", "natural"):
        fact_sec[split] = _fact_family_block(budget, FACT_COMPARISONS, suite="test", split=split)
    fact_val = _fact_family_block(budget, FACT_COMPARISONS, suite="val")
    res["fact_family"] = {
        "endpoint": ("frozen early-fact test suite pooled top-1 (600 tasks = 400 synthetic "
                     "[held-out TEST_NAMES/TEST_OBJECTS, held-out 'for' template, filler from "
                     "the frozen val stream] + 200 natural); in-bundle contrasts: paired exact "
                     "two-sided McNemar + task & book-cluster bootstrap 95% CI; read-only E10 "
                     "ref contrasts: per-book cluster bootstrap 95% CI on the pooled diff + "
                     "exact two-sided Fisher p (full) / paired McNemar + CIs (fast, E10 fast "
                     "per-task rows); Holm m=5; informative floor >= 30%; primary reading also "
                     "requires >= 90% pooled test top-1"),
        "holm_m": HOLM_M_FACT, "fact_floor": FACT_FLOOR,
        "primary_top1_min": PRIMARY_TOP1_MIN, "suite": "test", "n": SUITE_N["test"],
        "comparisons": fact_fam,
    }
    res["fact_split_secondary"] = {"holm_m": HOLM_M_FACT, "floor": FACT_FLOOR,
                                   "splits": fact_sec}
    res["fact_val_diagnostic"] = {"suite": "val", "n": SUITE_N["val"], "comparisons": fact_val,
                                  "note": "diagnostic only (not a verdict input)"}

    # ---- language-health family: lm_block BPB vs read-only E10 refs (Holm m=4, NI +0.02) ----
    lfam = {}
    for a, ref, label in LM_COMPARISONS:
        rec = _lm_vs_plain_one(evs[a], budget, ref_lang[ref])
        rec.update({"label": label, "a": a, "b": ref,
                    "reference_source": ref_lang[ref]["source"],
                    "reference_source_sha256": ref_lang[ref]["source_sha256"]})
        lfam[f"{a}_vs_{ref}"] = rec
    res["lm_family"] = {
        "endpoint": ("lm_block BPB (29 blocks x 8192 tokens; non-inferiority margin +0.02 BPB; "
                     "Holm m=4; cond arms evaluated on the STANDARD PLAIN PATH; always-on arms "
                     "on their memory path); fast: paired 29-book block bootstrap + task "
                     "bootstrap CI (E10 fast eval rows); full: point diff vs read-only E10 full "
                     "results (E10 per-book rows unavailable; E10 protocol point-only "
                     "convention: NI cleared iff diff <= +0.02; harm iff diff > +0.02)"),
        "holm_m": HOLM_M_LM, "ni_margin_bpb": LANG_NI_MARGIN_BPB, "comparisons": lfam,
    }
    # paired within-bundle lm_block contrasts (29-book paired block bootstrap)
    wfam = {}
    for a, b, label in WITHIN_LM_CONTRASTS:
        r = p8.cont_pair_test(_fams_rows(evs[a], "lm_block"), _fams_rows(evs[b], "lm_block"),
                              field="bpb", n_boot=int(N_BOOT))
        wfam[f"{a}_vs_{b}"] = {"label": label, "a": a, "b": b,
                               "mean_diff_bpb": r["mean_diff"],
                               "ci_block_bootstrap": r["cluster_bootstrap_ci"],
                               "task_bootstrap_ci": r["task_bootstrap_ci"], "n_blocks": r["n"]}
    res["lm_within_bundle"] = {"endpoint": "paired in-bundle lm_block BPB contrasts "
                                           "(29-book block bootstrap + task bootstrap 95% CI)",
                               "comparisons": wfam}
    lm_vs_plain = {}
    for arm in ARMS:
        r = _lm_vs_plain_one(evs[arm], budget, ref_lang[E10_PLAIN_REF])
        lm_vs_plain[arm] = {"lm_block_bpb_diff_vs_plain": r["mean_diff_bpb"],
                            "lm_block_ci": r["ci_block_bootstrap"],
                            "lm_block_task_ci": r["task_bootstrap_ci"],
                            "lm_block_paired": r["paired_block_rows"],
                            "cleared_non_inferior": r["cleared_non_inferior"],
                            "lm_block_harm": r["harm"], "bpb_arm": r["bpb_a"],
                            "bpb_e10_plain": r["bpb_b"]}
    res["lm_vs_plain_all_arms"] = lm_vs_plain

    # ---- no-harm families vs read-only e10-plain (Holm m=4: the 4 new arms) ----
    others = {}
    for fam in NO_HARM_FAMILIES:
        recs = {}
        ps_h = []
        for arm in ARMS:
            rows_a = _fams_rows(evs[arm], fam)
            rows_ref = (ref_lang[E10_PLAIN_REF]["rows"].get(fam)
                        if ref_lang[E10_PLAIN_REF].get("rows") else None)
            if rows_ref is not None:
                pt = _top1_pair(rows_a, rows_ref)
                pt["paired_task_rows"] = True
                pt["fisher_exact_p"] = None
                pt["method"] = "paired (E10 fast per-task rows available)"
                pval = pt["mcnemar_exact_p"]
            else:
                sm = ref_lang[E10_PLAIN_REF]["summaries"][fam]
                n_ref, k_ref = int(sm["n"]), int(sm["correct"])
                n_a = len(rows_a)
                k_a = sum(int(r["correct"]) for r in rows_a)
                p = fisher_two_sided(k_a, n_a - k_a, k_ref, n_ref - k_ref)
                pt = {"n": n_a, "a_k": k_a, "a_acc": round(k_a / n_a, 4),
                      "b_k": k_ref, "b_acc": round(k_ref / n_ref, 4),
                      "diff_pp": round(100.0 * (k_a / n_a - k_ref / n_ref), 2),
                      "mcnemar_exact_p": None, "fisher_exact_p": round(float(p), 6),
                      "cluster_bootstrap_pooled_ci_pp": None, "task_bootstrap_ci_pp": None,
                      "paired_task_rows": False,
                      "method": ("unpaired exact two-sided Fisher on pooled counts vs read-only "
                                 "E10 full results (E10 full per-task/per-book ruler rows "
                                 "unavailable)")}
                pval = p
            recs[arm] = {"label": f"{arm} vs {E10_PLAIN_REF}", "top1": pt}
            ps_h.append(float(pval))
        adjs_h = sc.holm(ps_h)
        for arm, pa in zip(ARMS, adjs_h):
            rec = recs[arm]
            r = rec["top1"]
            rec["holm_adjusted_p"] = round(float(pa), 6)
            if r.get("paired_task_rows"):
                ci = r["cluster_bootstrap_pooled_ci_pp"]
                rec["harm"] = bool(ci[1] < 0 and float(pa) < 0.05)
                rec["gain"] = bool(ci[0] > 0 and float(pa) < 0.05)
            else:
                rec["harm"] = bool(r["diff_pp"] < 0 and float(pa) < 0.05)
                rec["gain"] = bool(r["diff_pp"] > 0 and float(pa) < 0.05)
        others[fam] = recs
    res["other_families_vs_plain"] = {
        "comparator": E10_PLAIN_REF, "holm_m": HOLM_M_HARM, "families": others,
        "note": ("no-harm families vs the read-only E10 plain reference; fast: paired exact "
                 "McNemar + cluster CI (E10 fast rows); full: unpaired exact two-sided Fisher "
                 "on pooled counts (E10 full ruler per-task/per-book rows unavailable)"),
    }

    # ---- secondary recall_far family (Holm m=3; floor 5%) ----
    rfam = {}
    for a, b, label in RECALL_COMPARISONS:
        rows_a = _fams_rows(evs[a], p8.PRIMARY_FAMILY)
        if b == E8_PLAIN_REF:
            rfam[f"{a}_vs_{b}"] = {"label": label, "a": a, "b": b, "top1": None, "nll": None,
                                   "point_only": {"a_acc": evs[a]["families"][p8.PRIMARY_FAMILY]["summary"]["acc"],
                                                  "b_acc": _e8_recall_far_acc()}}
            continue
        ref_rows = ref_lang[b]["rows"].get("recall_far") if ref_lang[b].get("rows") else None
        if ref_rows is not None:
            pt = _top1_pair(rows_a, ref_rows)
            pt["paired_task_rows"] = True
            pt["fisher_exact_p"] = None
            ct = p8.cont_pair_test(rows_a, ref_rows, field="nll_per_token", n_boot=int(N_BOOT))
            pval = pt["mcnemar_exact_p"]
        else:
            pb = _e10_ref_recall_per_book(b)
            pt = _top1_vs_ref(rows_a, ref_pb=pb)
            ct = None
            pval = pt["fisher_exact_p"]
        rfam[f"{a}_vs_{b}"] = {"label": label, "a": a, "b": b, "top1": pt, "nll": ct}
    ps = [rfam[k]["top1"]["mcnemar_exact_p"] if rfam[k].get("top1") and rfam[k]["top1"].get("paired_task_rows")
          else (rfam[k]["top1"]["fisher_exact_p"] if rfam[k].get("top1") else None) for k in rfam]
    ps_ok = [float(p) for p in ps if p is not None]
    adjs = sc.holm(ps_ok)
    it = iter(adjs)
    for k, rec in rfam.items():
        if not rec.get("top1"):
            continue
        pa = next(it)
        pt = rec["top1"]
        rec["holm_adjusted_p"] = round(float(pa), 6)
        if pt.get("paired_task_rows"):
            ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
            ci_task = pt["task_bootstrap_ci_pp"]
            improving = pt["diff_pp"] > 0
            ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
            ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
            rec["cleared_gain"] = bool(improving and ci_cl_excl and ci_task_excl and
                                       float(pa) < 0.05 and pt["a_acc"] >= 0.05)
            rec["harm"] = bool(not improving and ci_cl_excl and ci_task_excl and float(pa) < 0.05)
        else:
            ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
            improving = pt["diff_pp"] > 0
            ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
            rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
            rec["cleared_gain"] = bool(improving and ci_cl_excl and float(pa) < 0.05 and pt["a_acc"] >= 0.05)
            rec["harm"] = bool(not improving and ci_cl_excl and float(pa) < 0.05)
    res["recall_family_secondary"] = {
        "endpoint": ("recall_far span-exact top-1 (frozen 8k ruler v1, 232 tasks; secondary; "
                     "paired exact McNemar + 29-book cluster bootstrap + task bootstrap 95% CI; "
                     "Holm m=3; floor >= 5%; read-only E10 refs: per-book cluster bootstrap CI + "
                     "exact Fisher at full / paired at fast)"),
        "holm_m": HOLM_M_RECALL, "recall_far_floor": 0.05, "comparisons": rfam,
    }

    # ---- MDE ----
    k_min_f = e10.mcnemar_min_discordant(0.05, HOLM_M_FACT)
    p0_fact = fact_fam[f"{PRIMARY}[memory]_vs_{E10_PLAIN_REF}[truncated]"]["top1"]["b_acc"]
    k_min_r = e10.mcnemar_min_discordant(0.05, HOLM_M_RECALL)
    p0_far = ref_lang[E10_PLAIN_REF]["summaries"]["recall_far"]["acc"]
    res["mde"] = {
        "fact_n": SUITE_N["test"], "p0_fact_plain_truncated_acc": p0_fact,
        "fact_normal_approx_mde_pp_at_p0": sc.mde_pp(p0_fact, SUITE_N["test"]),
        "fact_min_discordant_net_gains_holm5_zero_losses": k_min_f,
        "fact_min_discordant_pp": round(100.0 * k_min_f / SUITE_N["test"], 2),
        "fact_informative_floor_frac": FACT_FLOOR,
        "fact_informative_floor_k": int(math.ceil(FACT_FLOOR * SUITE_N["test"])),
        "primary_top1_min": PRIMARY_TOP1_MIN,
        "primary_top1_min_k": int(math.ceil(PRIMARY_TOP1_MIN * SUITE_N["test"])),
        "recall_far_n": int(ref_lang[E10_PLAIN_REF]["summaries"]["recall_far"]["n"]),
        "p0_recall_far_acc": p0_far,
        "recall_normal_approx_mde_pp_at_p0": sc.mde_pp(p0_far, int(ref_lang[E10_PLAIN_REF]["summaries"]["recall_far"]["n"])),
        "recall_min_discordant_net_gains_holm3_zero_losses": k_min_r,
        "note": ("4-way candidate chance level is 25%; informative floor >= 30% (180/600); the "
                 "primary reading additionally requires >= 90% pooled test top-1 (540/600)."),
    }

    # ---- plug-in diagnostics (within-checkpoint; paired) ----
    plugs_out = {}
    for (arm, plug), pev in plug_evs.items():
        key = f"{arm}@{plug}"
        std = evs[arm]
        rec = {"summaries": {fam: pev["families"][fam]["summary"] for fam in p8.FAMILIES},
               "attn_mass_on_memory": pev.get("attn_mass_on_memory"), "mode": pev.get("mode"),
               "mode_description": pev.get("mode_description")}
        for fam in ("recall_far", "cloze_open", "cloze_mc", "recall_near"):
            pt = _top1_pair(_fams_rows(std, fam), _fams_rows(pev, fam))
            rec[f"{fam}_std_vs_plug"] = {"top1": pt}
        lb = p8.cont_pair_test(_fams_rows(std, "lm_block"), _fams_rows(pev, "lm_block"),
                               field="bpb", n_boot=int(N_BOOT))
        rec["lm_block_std_vs_plug"] = {"mean_diff_bpb": lb["mean_diff"],
                                       "ci": lb["cluster_bootstrap_ci"],
                                       "task_ci": lb["task_bootstrap_ci"]}
        plugs_out[key] = rec
    res["plugs"] = plugs_out

    # ---- forced-memory stress diagnostic (primary @forced_mem) ----
    stress = None
    if (PRIMARY, "forced_mem") in plug_evs:
        pev = plug_evs[(PRIMARY, "forced_mem")]
        std = evs[PRIMARY]
        sb = {"arm": PRIMARY, "plug": "forced_mem",
              "mode": pev.get("mode"), "mode_description": pev.get("mode_description"),
              "summaries": {fam: pev["families"][fam]["summary"] for fam in p8.FAMILIES},
              "attn_mass_on_memory": pev.get("attn_mass_on_memory"), "families": {}}
        lb = p8.cont_pair_test(_fams_rows(pev, "lm_block"), _fams_rows(std, "lm_block"),
                               field="bpb", n_boot=int(N_BOOT))
        sb["lm_block_forced_vs_standard"] = {
            "mean_diff_bpb": lb["mean_diff"], "ci": lb["cluster_bootstrap_ci"],
            "task_ci": lb["task_bootstrap_ci"],
            "forced_harm": bool(lb["mean_diff"] > LANG_NI_MARGIN_BPB and lb["cluster_bootstrap_ci"][0] > 0.0),
            "forced_ni_cleared": bool(lb["mean_diff"] <= LANG_NI_MARGIN_BPB and lb["cluster_bootstrap_ci"][1] <= LANG_NI_MARGIN_BPB),
        }
        ps_s = []
        keys_s = []
        for fam in NO_HARM_FAMILIES:
            pt = _top1_pair(_fams_rows(pev, fam), _fams_rows(std, fam))   # a=forced, b=standard
            keys_s.append(fam)
            sb["families"][fam] = {"top1": pt}
            ps_s.append(float(pt["mcnemar_exact_p"]))
        adjs_s = sc.holm(ps_s)
        fam_harm = False
        for fam, pa in zip(keys_s, adjs_s):
            r = sb["families"][fam]["top1"]
            ci = r["cluster_bootstrap_pooled_ci_pp"]
            fam_h = bool(ci[1] < 0 and float(pa) < 0.05)
            sb["families"][fam].update({"holm_adjusted_p": round(float(pa), 6), "harm": fam_h})
            fam_harm = bool(fam_harm or fam_h)
        sb["forced_memory_stress_harms_language"] = bool(
            sb["lm_block_forced_vs_standard"]["forced_harm"] or fam_harm)
        sb["reading"] = ("if the standard conditional eval is clean but forced memory still "
                         "harms, the interface is safe only when query-gated, not always-on")
        stress = sb
    res["forced_memory_stress"] = stress

    # ---- interface diagnostics ----
    diag = {}
    for arm in ARMS:
        rec = {}
        for mode in FACT_MODES[arm]:
            for suite in ("test", "val"):
                dq = _fact_eval(budget, arm, mode)["suites"][suite].get("diagnostics") or {}
                rec[f"{mode}_{suite}"] = dq
        rec["ruler_attn"] = evs[arm].get("attn_mass_on_memory")
        diag[arm] = rec
    res["diagnostics"] = diag

    # ---- descriptive replication comparison vs read-only E10b parent (NOT a verdict input) ----
    d_b, p_b = _e10b_ref_doc(budget)
    e10b_pb = _e10b_primary_per_book(budget)
    rows_p = _fact_rows(_fact_eval(budget, PRIMARY, "memory"), "test")
    pb_c = _per_book_from_rows(rows_p)
    rep_primary = None
    if sorted(pb_c) == sorted(e10b_pb) and all(pb_c[c]["n"] == e10b_pb[c]["n"] for c in e10b_pb):
        n_b = {c: e10b_pb[c]["n"] for c in e10b_pb}
        ka_b = {c: pb_c[c]["k"] for c in e10b_pb}
        kb_b = {c: e10b_pb[c]["k"] for c in e10b_pb}
        N_b = sum(n_b.values())
        k_a_b, k_b_b = sum(ka_b.values()), sum(kb_b.values())
        rep_primary = {
            "a_k": int(k_a_b), "a_acc": round(k_a_b / N_b, 4),
            "b_k": int(k_b_b), "b_acc": round(k_b_b / N_b, 4),
            "diff_pp": round(100.0 * (k_a_b - k_b_b) / N_b, 2),
            "cluster_bootstrap_pooled_ci_pp": _cluster_boot_counts(ka_b, kb_b, n_b),
            "fisher_exact_p": round(float(fisher_two_sided(k_a_b, N_b - k_a_b, k_b_b, N_b - k_b_b)), 6),
            "a_seed": SEED, "b_seed": BASE_SEED,
            "method": ("unpaired per-book cluster bootstrap CI on pooled diff + exact two-sided "
                       "Fisher on pooled counts (E10b results per_book counts; descriptive only)"),
        }
    rep_arms = {}
    for arm in ARMS:
        eb = d_b["arms"][arm]
        a = res["arms"][arm]
        eb_s, a_s = eb["summaries"], a["summaries"]
        rec = {}
        for fam in p8.FAMILIES:
            fa, fb = a_s[fam], eb_s[fam]
            if fam == "lm_block":
                rec[f"{fam}_e10c_bpb"] = fa["bpb"]
                rec[f"{fam}_e10b_bpb"] = fb["bpb"]
                rec[f"{fam}_diff_e10c_minus_e10b"] = round(float(fa["bpb"] - fb["bpb"]), 6)
            else:
                rec[f"{fam}_e10c_acc"] = fa["acc"]
                rec[f"{fam}_e10b_acc"] = fb["acc"]
                rec[f"{fam}_diff_pp_e10c_minus_e10b"] = round(100.0 * (float(fa["acc"]) - float(fb["acc"])), 2)
        rec["val_bpb_e10c"] = (a.get("val") or {}).get("val_bpb")
        rec["val_bpb_e10b"] = (eb.get("val") or {}).get("val_bpb")
        rec["earlyfact_test_top1_e10c"] = {m: ((a.get("fact_summaries") or {}).get(m, {})
                                              .get("test", {}).get("top1")) for m in FACT_MODES[arm]}
        rec["earlyfact_test_top1_e10b"] = {m: ((eb.get("fact_summaries") or {}).get(m, {})
                                              .get("test", {}).get("top1")) for m in FACT_MODES[arm]}
        rep_arms[arm] = rec
    res["readonly_e10b_refs"] = {
        "parent_card": PARENT_E10B_CARD, "seed": BASE_SEED, "reading": d_b.get("reading"),
        "primary_earlyfact_test_top1_reported": (d_b.get("reading_detail") or {}).get("primary_test_top1"),
        "source": _rel(p_b), "source_sha256": sha_or_none(p_b),
        "arms": {arm: {"summaries": d_b["arms"][arm]["summaries"],
                       "val_bpb": (d_b["arms"][arm].get("val") or {}).get("val_bpb"),
                       "fact_summaries": d_b["arms"][arm].get("fact_summaries")}
                 for arm in ARMS},
        "replication_vs_e10b": {
            "primary_earlyfact_test_top1": rep_primary,
            "arms": rep_arms,
            "note": ("DESCRIPTIVE replication-consistency side-by-side vs the read-only E10b "
                     "seed-20261224 parent; NOT a verdict input — the E10c reading applies the "
                     "SAME pre-registered conditions to the seed-20261225 arms against the "
                     "read-only E10 refs."),
        },
    }

    # ---- retention guard ----
    ret = {}
    for arm in ARMS:
        lm_ = lm_vs_plain[arm]
        harm_fams = [fam for fam in NO_HARM_FAMILIES if others[fam].get(arm, {}).get("harm", False)]
        ret[arm] = {"lm_block_bpb_diff_vs_plain": lm_["lm_block_bpb_diff_vs_plain"],
                    "lm_block_ci": lm_["lm_block_ci"], "lm_block_harm": lm_["lm_block_harm"],
                    "harm_families": harm_fams,
                    "healthy": bool(not lm_["lm_block_harm"] and not harm_fams)}
    res["retention_guard"] = ret

    # ---- fast gate (pre-registered; E8/E10 gate convention) ----
    gate = {
        "criteria": {"i_all_completed_finite_loss_decreased": None,
                     "ii_mechanism_engaged": None,
                     "iii_objective_language_sanity": None,
                     "iv_audit_ok": None},
        "criteria_notes": {
            "i_all_completed_finite_loss_decreased": "all 4 arms completed target steps, finite "
                "loss, last logged ce_ntp < first logged ce_ntp",
            "ii_mechanism_engaged": "primary tail-25% train diagnostics: mem_norm>0.01, "
                "mem_task_diff>0.01, mean attn mass on memory tokens (last query token, "
                "L0/L1)>0.02; shuffled arm tail mem_norm>0.01; posfix arm tail "
                "mem_ntp_norm>0.01 (always-on memory path active)",
            "iii_objective_language_sanity": "primary standard (plain path) lm_block BPB <= "
                f"E8 fast plain ref {E8_PLAIN_FAST_BPB} + {FAST_BPB_TOL} AND <= E10 fast "
                f"e10-plain {E10_FAST_PLAIN_BPB} + {FAST_BPB_TOL} (trained plain path not "
                "collapsed at 300 steps)",
            "iv_audit_ok": "runs/plastic_8k_2l_e10c/audit_2l_e10c.json all_ok",
        },
        "fact_learnability_diagnostic": {},
        "arms": {},
    }
    for arm in ARMS:
        tr = res["arms"][arm]["train"]
        hist = []
        tp = train_dir(budget, arm) / "train.json"
        if tp.exists():
            hist = [h for h in _read_json(tp).get("history", []) if "loss" in h]
        ok_tr = bool(tr and tr.get("completed") and tr.get("step") == tr.get("target_steps") and
                     hist and math.isfinite(hist[-1]["loss"]) and
                     hist[-1]["ce_ntp"] < hist[0]["ce_ntp"])
        gate["arms"][arm] = {
            "completed": bool(tr and tr.get("completed")),
            "step": (tr or {}).get("step"),
            "first_ce_ntp": hist[0]["ce_ntp"] if hist else None,
            "tail_ce_ntp": hist[-1]["ce_ntp"] if hist else None,
            "first_ce_fact": hist[0]["ce_fact"] if hist else None,
            "tail_ce_fact": hist[-1]["ce_fact"] if hist else None,
            "tail_loss": hist[-1]["loss"] if hist else None,
            "finite_decreasing": ok_tr,
        }
    prim_tail = res["arms"][PRIMARY]["train_diagnostics_tail"] or {}
    shuf_tail = res["arms"][SHUFFLED]["train_diagnostics_tail"] or {}
    pos_tail = res["arms"][POSFIX]["train_diagnostics_tail"] or {}
    attn_tail = 0.5 * ((prim_tail.get("attn_mass_mem_last_L0") or 0.0) +
                       (prim_tail.get("attn_mass_mem_last_L1") or 0.0))
    mech_ok = bool(
        (prim_tail.get("mem_norm") or 0.0) > MEM_NORM_MIN and
        (prim_tail.get("mem_task_diff") or 0.0) > 0.01 and
        attn_tail > ATTN_UNUSED_MASS and
        (shuf_tail.get("mem_norm") or 0.0) > MEM_NORM_MIN and
        (pos_tail.get("mem_ntp_norm") or 0.0) > MEM_NORM_MIN)
    gate["primary_tail"] = prim_tail
    gate["shuffled_tail"] = shuf_tail
    gate["posfix_tail"] = pos_tail
    gate["primary_tail_attn_mass_mean_blocks"] = round(float(attn_tail), 6)
    gate["criteria"]["ii_mechanism_engaged"] = mech_ok
    diagf = {"original_draft_criterion": "primary tail-25% train ce_fact mean < first logged ce_fact",
             "per_arm": {}}
    for arm in ARMS:
        tp_ = train_dir(budget, arm) / "train.json"
        if not tp_.exists():
            continue
        hh_ = [h for h in _read_json(tp_).get("history", []) if "ce_fact" in h]
        if not hh_:
            continue
        cf_ = [float(h["ce_fact"]) for h in hh_]
        k_ = max(1, len(cf_) // 4)
        diagf["per_arm"][arm] = {
            "series": [round(x, 4) for x in cf_],
            "steps": [h["step"] for h in hh_],
            "first": round(cf_[0], 4), "mean": round(float(np.mean(cf_)), 4),
            "sd": round(float(np.std(cf_)), 4),
            "first25_mean": round(float(np.mean(cf_[:k_])), 4),
            "last25_mean": round(float(np.mean(cf_[-k_:])), 4),
            "last": round(cf_[-1], 4),
            "draft_criterion_met": bool(float(np.mean(cf_[-k_:])) < cf_[0]),
        }
    diagf["verdict"] = ("informational only: per-step ce_fact is a 2-task batch statistic; "
                        "the draft criterion cannot separate task-mix variance from learning at "
                        "300 steps - the fast gate uses the 4 E8/E10-convention criteria")
    gate["fact_learnability_diagnostic"] = diagf
    p0_bpb = evs[PRIMARY]["families"]["lm_block"]["summary"]["bpb"]
    gate["primary_standard_lm_block_bpb"] = p0_bpb
    gate["e8_plain_fast_ref_bpb"] = E8_PLAIN_FAST_BPB
    gate["e10_plain_fast_ref_bpb"] = E10_FAST_PLAIN_BPB
    gate["fast_bpb_tol"] = FAST_BPB_TOL
    gate["criteria"]["iii_objective_language_sanity"] = bool(
        p0_bpb <= E8_PLAIN_FAST_BPB + FAST_BPB_TOL and
        p0_bpb <= E10_FAST_PLAIN_BPB + FAST_BPB_TOL)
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
    fkey = lambda a, ma, b, mb: f"{a}[{ma}]_vs_{b}[{mb}]"
    f_a = fact_fam[fkey(PRIMARY, "memory", SHUFFLED, "learned")]["cleared_gain"]
    f_b = fact_fam[fkey(PRIMARY, "memory", E10_PARAM_PLAIN_REF, "truncated")]["cleared_gain"]
    f_c = fact_fam[fkey(PRIMARY, "memory", E10_PLAIN_REF, "truncated")]["cleared_gain"]
    f_d = fact_fam[fkey(PRIMARY, "memory", E10_PLAIN_REF, "note")]["cleared_gain"]
    f_e = fact_fam[fkey(PRIMARY, "memory", PRIMARY, "memoff")]["cleared_gain"]
    prim_top1 = fact_fam[fkey(PRIMARY, "memory", E10_PLAIN_REF, "truncated")]["top1"]["a_acc"]
    prim_fact_controls_cleared = bool(f_a and f_b and f_c and f_d)
    primary_cleared = bool(prim_fact_controls_cleared and prim_top1 >= PRIMARY_TOP1_MIN)
    l_a_rec = lfam[f"{PRIMARY}_vs_{E10_PLAIN_REF}"]
    l_b_rec = lfam[f"{PRIMARY}_vs_{E10_PARAM_PLAIN_REF}"]
    l_a, l_b = bool(l_a_rec["cleared_non_inferior"]), bool(l_b_rec["cleared_non_inferior"])
    l_a_harm, l_b_harm = bool(l_a_rec["harm"]), bool(l_b_rec["harm"])
    family_harm = any(others[fam].get(PRIMARY, {}).get("harm", False) for fam in NO_HARM_FAMILIES)
    lang_harm = bool(l_a_harm or l_b_harm or family_harm)
    dprim = diag[PRIMARY].get("memory_test") or {}
    attn0 = (dprim.get("attn_last_L0") or {}).get("mean")
    attn1 = (dprim.get("attn_last_L1") or {}).get("mean")
    attn_mass = None
    if attn0 is not None and attn1 is not None:
        attn_mass = round(0.5 * (float(attn0) + float(attn1)), 6)
    elif attn0 is not None:
        attn_mass = round(float(attn0), 6)
    mem_norm_prim = (dprim.get("mem_norm") or {}).get("mean")
    attn_unused = bool((attn_mass is not None and attn_mass < ATTN_UNUSED_MASS) or
                       (mem_norm_prim is not None and float(mem_norm_prim) < MEM_NORM_MIN) or
                       (not f_a and not prim_fact_controls_cleared))
    recall_harm = bool(any(rfam[k].get("harm", False) for k in rfam))
    retention_ok = bool(ret[PRIMARY]["healthy"])
    memoff_bpb = (plugs_out.get(f"{PRIMARY}@memoff", {}).get("summaries", {})
                  .get("lm_block", {}) or {}).get("bpb")
    memoff_ok = bool(memoff_bpb is not None and
                     float(memoff_bpb) <= float(e10_plain_bpb) + LANG_NI_MARGIN_BPB)
    audit_ok2 = bool(gate["criteria"]["iv_audit_ok"])

    def _removes_harm(arm):
        lm_ = lm_vs_plain[arm]
        fam_h = [fam for fam in NO_HARM_FAMILIES if others[fam].get(arm, {}).get("harm", False)]
        mb = (plugs_out.get(f"{arm}@memoff", {}).get("summaries", {})
              .get("lm_block", {}) or {}).get("bpb")
        mb_ok = bool(mb is not None and float(mb) <= float(e10_plain_bpb) + LANG_NI_MARGIN_BPB)
        return bool((not lm_["lm_block_harm"]) and lm_["lm_block_bpb_diff_vs_plain"] <= LANG_NI_MARGIN_BPB
                    and not fam_h and mb_ok), {"lm_block_bpb_diff_vs_plain": lm_["lm_block_bpb_diff_vs_plain"],
                                               "lm_block_harm": lm_["lm_block_harm"],
                                               "harm_families": fam_h, "memoff_bpb": mb,
                                               "memoff_ok": mb_ok}

    drop_ok, drop_detail = _removes_harm(DROPOUT)
    pos_ok, pos_detail = _removes_harm(POSFIX)
    shuf_ok, shuf_detail = _removes_harm(SHUFFLED)

    reading = replication_reading(primary_cleared, attn_unused, lang_harm, retention_ok,
                                  memoff_ok, l_a, l_b)
    if not audit_ok2:
        reading += "_AUDIT_NOT_OK"
    stress_harms = bool(stress and stress.get("forced_memory_stress_harms_language"))
    detail = {
        "F-A_cond_gt_shuffled_cleared": f_a,
        "F-B_cond_gt_readonly_e10_param_plain_cleared": f_b,
        "F-C_cond_gt_readonly_e10_plain_truncated_cleared": f_c,
        "F-D_cond_gt_readonly_e10_external_note_cleared": f_d,
        "F-E_cond_gt_own_memoff_cleared": f_e,
        "primary_fact_controls_cleared_F-A..F-D": prim_fact_controls_cleared,
        "primary_test_top1": prim_top1,
        "primary_top1_min": PRIMARY_TOP1_MIN,
        "primary_cleared": primary_cleared,
        "L-A_ni_cond_vs_e10_plain_bpb": l_a, "L-B_ni_cond_vs_e10_param_plain_bpb": l_b,
        "L-A_harm": l_a_harm, "L-B_harm": l_b_harm, "family_harm_primary": family_harm,
        "language_harm_primary": lang_harm, "recall_far_harm_primary": recall_harm,
        "attn_mass_on_memory_taskbed_mean_blocks": attn_mass,
        "mem_norm_taskbed_mean": mem_norm_prim,
        "attn_unused_threshold": ATTN_UNUSED_MASS, "attn_unused": attn_unused,
        "retention_guard_healthy_primary": retention_ok,
        "primary_memoff_plug_lm_block_bpb": memoff_bpb, "e10_plain_lm_block_bpb": e10_plain_bpb,
        "primary_memoff_parity_within_margin": memoff_ok,
        "audit_ok": audit_ok2,
        "cond_shuffled_removes_harm": shuf_ok, "dropout_removes_harm": drop_ok,
        "posfix_removes_harm": pos_ok,
        "forced_memory_stress_harms_language": stress_harms,
        "forced_memory_stress_reading": stress.get("reading") if stress else None,
        "cond_standard_ruler_mode": evs[PRIMARY].get("mode"),
        "cond_test_top1": prim_top1,
        "plain_truncated_test_top1": fact_fam[fkey(PRIMARY, "memory", E10_PLAIN_REF, "truncated")]["top1"]["b_acc"],
        "cond_recall_far_acc": evs[PRIMARY]["families"]["recall_far"]["summary"]["acc"],
        "e10_plain_recall_far_acc": ref_lang[E10_PLAIN_REF]["summaries"]["recall_far"]["acc"],
        "dropout_detail": drop_detail, "posfix_detail": pos_detail,
        "cond_shuffled_detail": shuf_detail,
    }
    res["reading"] = reading
    res["reading_detail"] = detail
    res["falsification"] = {
        "rule": ("E10c independent-seed replication (seed 20261225) of the E10b candidate: "
                 "primary `e10b-cond-mem` must clear ALL early-fact controls (F-A vs shuffled-"
                 "conditional arm, F-B vs read-only E10 param-matched plain, F-C vs read-only "
                 "e10-plain truncated, F-D vs read-only e10-plain external-note; paired exact "
                 "McNemar + cluster/task CIs where both arms are in-bundle, per-book cluster CI "
                 "+ exact Fisher for read-only refs; Holm m=5; floor >= 30%) AND reach >= 90% "
                 "pooled test top-1 AND show no language harm on the frozen 8k ruler's standard "
                 "PLAIN-PATH eval (lm_block BPB non-inferior vs e10-plain and e10-param-plain at "
                 "+0.02 BPB; no cloze_open/cloze_mc/recall_near harm vs e10-plain) with a healthy "
                 "retention guard AND @memoff plug BPB <= e10-plain + 0.02 -> "
                 "SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE_REPLICATED. If early-fact fails/collapses "
                 "or the attention mass on memory tokens is ~0 (< 0.02) -> "
                 "SELECTIVE_MEMTOKEN_REPLICATION_FAILED_FACT. If early-fact passes but standard "
                 "language harm / unhealthy retention / @memoff parity failure occurs -> "
                 "SELECTIVE_MEMTOKEN_REPLICATION_FAILED_LANGUAGE_HARM. If early-fact passes, no "
                 "harm, but a required NI condition is not met -> "
                 "SELECTIVE_MEMTOKEN_REPLICATION_FAILED_UNCLEARED. suffix _AUDIT_NOT_OK if the "
                 "audit fails. Forced-memory stress is reported honestly (if standard clean but "
                 "forced harms -> safe only when query-gated, not always-on); the descriptive "
                 "E10b side-by-side is not a verdict input; no rescue/arm tweaks; no 6L work."),
    }
    res["verdict"] = {
        "budget_verdict": ("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE" if budget == FAST else
                           "INDEPENDENT_SEED_REPLICATION_PRE_REGISTERED"),
        "fast_gate_passed": gate["passed"],
        "fast_verdict": ("FAST_GATE_PASSED_RUN_FULL_ON_RENTAL" if gate["passed"] else
                         "TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED"),
        "reading": reading,
        "scientific_verdict_if_full_budget": reading,
        "replicated": bool(reading == READ_REPLICATED and audit_ok2),
        "replication_of": (f"E10b {E10B_READING} (seed {BASE_SEED}, card {PARENT_E10B_CARD}, "
                           f"commit 4d55f31)"),
        "replication_seed": SEED,
        "reading_scope": (
            "the reading string is the pre-registered FULL-budget E10c replication rule applied "
            "mechanically to this budget's statistics; at the 300-step fast budget (1.23M "
            "tokens) it is NOT evidential (protocol: fast reports the same statistics "
            "descriptively). The fast gate, not this string, decides on the full-budget "
            "rental run."),
        "detail": detail,
        "policy": ("fast = pre-registered local gate only (non-evidential); full 140M arms run "
                   "ONLY on a rented cheaper (8 GB) GPU by the operator via rental_e10c_run.sh; "
                   "no 6L/8k work here; worker never rents."),
    }
    res = _jsonable(res)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = render_results_md(res, evs)
    out_md.write_text(md, encoding="utf-8")
    print(f"[e10c-summarize] budget={budget} reading={reading} fast_gate={gate['passed']} "
          f"wrote {out_json.name} + {out_md.name}", flush=True)
    return res


OBJECTIVE_SPEC = {
    "loss_formula": ("CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets) + 0.01 * "
                     "CE_fact(2 frozen early-fact tasks per step, 4-way candidate CE). "
                     "e10b-cond-mem / e10b-cond-mem-shuffled: CE_ntp is a PLAIN forward (no "
                     "memory tokens) and ONLY CE_fact uses the memory path (A -> K=8 memory "
                     "tokens at dedicated positions -> Q); e10b-dropout / e10b-posfix: CE_ntp "
                     "also uses the memory path (each NTP window preceded by K=8 memory tokens "
                     "written from the up-to-768 preceding stream tokens); dropout nulls p=0.5 "
                     "of the 8 NTP windows per step (K zero vectors) deterministically"),
    "lam_fact": LAM_FACT,
    "ntp_windows_per_step": NTP_SLOTS,
    "ntp_targets_per_step": NTP_TOKENS_PER_STEP,
    "tokens_per_step": TOKENS_PER_STEP,
    "earlyfact_tasks_per_step": 2,
    "earlyfact_task_kinds": ["synthetic carry (possessive template, TRAIN_NAMES/TRAIN_OBJECTS)",
                             "natural early-fact (real sentence from frozen train.bin)"],
    "early_fact_units": ("CE_fact = mean over the 2 tasks of the 4-way candidate cross-entropy "
                         "of the 4 single-token place candidates at the last query token"),
    "episodes_used": False,
    "memory_dropout": {"arm": DROPOUT, "p": DROPOUT_P, "rng": DROPOUT_RNG_SCHEME,
                       "applies_to": "NTP windows only; fact-path memory always on; OFF at eval"},
    "note": ("identical data/order/seed/steps/objective across the 4 new arms; the frozen "
             "early-fact plan/suites and NTP windows are the hash-verified E10 assets; the "
             "plain NTP path of the conditional arms is trained from scratch (not frozen/wrapped)."),
}


def _fmt_ci(ci):
    if ci is None:
        return "n/a"
    return f"[{ci[0]}, {ci[1]}]"


def render_results_md(res, evs):
    L = []
    A = L.append
    b = res["budget_spec"]
    A(f"# E10c — independent-seed replication (seed {res['seed']}, E10b parent seed "
      f"{BASE_SEED}) of the E10b selective, position-safe attention-read memory-token "
      f"interface on 2L/8k language — {res['budget']} budget results (card `{CARD}`)")
    A("")
    A(f"Evidence label: **{res['evidence_label']}**")
    A("")
    A(f"- budget: {b['steps']} steps × {b['tokens_per_step']:,} tokens = "
      f"{b['tokens_total']:,} tokens/arm; warmup {b['warmup']}; seed {res['seed']} "
      f"(E10b parent seed {BASE_SEED}; DATA_SEED {DATA_SEED})")
    A(f"- objective: `{res['objective']['loss_formula']}`")
    A(f"- reading: **`{res['verdict']['reading']}`** (mechanical full-budget replication rule "
      f"applied to this budget; NOT evidential at fast — see `reading_scope`) · replicated: "
      f"`{res['verdict'].get('replicated')}` · fast gate passed: "
      f"`{res['verdict']['fast_gate_passed']}` ({res['verdict']['fast_verdict']})")
    A(f"- protocol: `{res['protocol']}` · replication of `{res['verdict'].get('replication_of')}` "
      f"· reading detail: primary test top-1 {res['reading_detail']['primary_test_top1']}, "
      f"F-A..F-D cleared {res['reading_detail']['primary_fact_controls_cleared_F-A..F-D']}, "
      f"language_harm {res['reading_detail']['language_harm_primary']}, "
      f"retention healthy {res['reading_detail']['retention_guard_healthy_primary']}, "
      f"@memoff parity {res['reading_detail']['primary_memoff_parity_within_margin']}, "
      f"dropout_removes_harm {res['reading_detail']['dropout_removes_harm']}, "
      f"posfix_removes_harm {res['reading_detail']['posfix_removes_harm']}, "
      f"forced_memory_stress_harms {res['reading_detail']['forced_memory_stress_harms_language']}")
    A("")
    A("## Arms")
    A("")
    A("| arm | role | kind | NTP mem | params | added | FLOPs/tok | recall_far | lm_block BPB | val NLL | earlyfact test top1 | train s | peak VRAM MB |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        a = res["arms"][arm]
        sm = a["summaries"]
        fs = (a.get("fact_summaries") or {})
        best = fs.get("memory") or fs.get("learned") or {}
        tsum = (best.get("test") or {}) if best else {}
        tr = a.get("train") or {}
        val = a.get("val") or {}
        A(f"| `{arm}` | {a['role']} | {a['kind']} | {a['ntp_memory']} | {a['params']:,} | "
          f"{a['added_params']:,} | {a['flops_per_token']['total']:,} | "
          f"{sm['recall_far']['acc']:.4f} ({sm['recall_far']['correct']}/{sm['recall_far']['n']}) | "
          f"{sm['lm_block']['bpb']:.5f} | {val.get('val_nll', float('nan')):.4f} | "
          f"{tsum.get('top1', 'n/a')} | {tr.get('train_seconds', 'n/a')} | "
          f"{tr.get('peak_vram_mib', 'n/a')} |")
    A("")
    A(f"Read-only E10 references (never modified): `e10-plain` lm_block BPB "
      f"{res['readonly_e10_refs']['e10-plain']['lm_block_bpb']}, `e10-param-plain` "
      f"{res['readonly_e10_refs']['e10-param-plain']['lm_block_bpb']} (source "
      f"`{res['readonly_e10_refs']['e10-plain']['source']}`); E8 plain `e8-p0-obj001` "
      f"lm_block BPB {res['readonly_e10_refs']['e8-p0-obj001']['lm_block_bpb']}, recall_far "
      f"{res['readonly_e10_refs']['e8-p0-obj001']['recall_far_acc']}.")
    A("")
    rb = res.get("readonly_e10b_refs")
    if rb:
        A("## Replication vs read-only E10b parent (seed 20261224) — descriptive, NOT a verdict input")
        A("")
        A(f"- parent: card `{rb['parent_card']}`, seed {rb['seed']}, reading `{rb['reading']}`, "
          f"source `{rb['source']}` (sha `{rb['source_sha256']}`)")
        rp = (rb.get("replication_vs_e10b") or {}).get("primary_earlyfact_test_top1")
        if rp:
            A(f"- primary early-fact test top-1: E10c {rp['a_acc']:.4f} ({rp['a_k']}/600) vs "
              f"E10b {rp['b_acc']:.4f} ({rp['b_k']}/600), diff {rp['diff_pp']:+.2f} pp, "
              f"cluster CI {_fmt_ci(rp['cluster_bootstrap_pooled_ci_pp'])}, Fisher p "
              f"{rp['fisher_exact_p']}")
        A("")
        A("| arm | lm_block BPB E10c / E10b | cloze_mc E10c / E10b | recall_near E10c / E10b | recall_far E10c / E10b | early-fact test top1 E10c / E10b |")
        A("|---|---|---|---|---|---|")
        for arm in ARMS:
            r = (rb.get("replication_vs_e10b") or {}).get("arms", {}).get(arm)
            if not r:
                continue
            et_c = r.get("earlyfact_test_top1_e10c") or {}
            et_b = r.get("earlyfact_test_top1_e10b") or {}
            mk = "memory" if "memory" in et_c else "learned"
            A(f"| `{arm}` | {r['lm_block_e10c_bpb']:.5f} / {r['lm_block_e10b_bpb']:.5f} | "
              f"{r['cloze_mc_e10c_acc']:.4f} / {r['cloze_mc_e10b_acc']:.4f} | "
              f"{r['recall_near_e10c_acc']:.4f} / {r['recall_near_e10b_acc']:.4f} | "
              f"{r['recall_far_e10c_acc']:.4f} / {r['recall_far_e10b_acc']:.4f} | "
              f"{et_c.get(mk)} / {et_b.get(mk)} |")
        A("")
        A((rb.get("replication_vs_e10b") or {}).get("note", ""))
        A("")
    A("## Frozen 8k dev ruler families (frozen v1 sha `013f9f75d411f01f`, 696 tasks; cond arms on "
      "their STANDARD PLAIN path, always-on arms on their memory path)")
    A("")
    A("| arm | mode | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 | attn mass (lm_block) |")
    A("|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        sm = res["arms"][arm]["summaries"]
        am = (res["arms"][arm].get("attn_mass_on_memory") or {}).get("lm_block", {}) or {}
        A(f"| `{arm}` | {res['arms'][arm]['standard_ruler_mode']} | {sm['cloze_open']['acc']:.4f} | "
          f"{sm['cloze_mc']['acc']:.4f} | {sm['recall_far']['acc']:.4f} | "
          f"{sm['recall_near']['acc']:.4f} | {sm['lm_block']['bpb']:.5f} | "
          f"{sm['lm_block']['top1']:.4f} | {am.get('attn_mass_on_memory_mean')} |")
    A("")
    A("## Primary family — frozen early-fact test suite pooled top-1 (600 tasks; Holm m=5, floor >= 30%, primary reading requires >= 90%)")
    A("")
    A("| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | direction | a acc | b acc | method |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for key, rec in res["fact_family"]["comparisons"].items():
        pt = rec["top1"]
        pv = pt.get("mcnemar_exact_p")
        pv_s = f"McNemar {pv}" if pv is not None else f"Fisher {pt.get('fisher_exact_p')}"
        A(f"| {rec['label']} | {pt['diff_pp']:+.2f} | "
          f"{_fmt_ci(pt['cluster_bootstrap_pooled_ci_pp'])} | {_fmt_ci(pt.get('task_bootstrap_ci_pp'))} | "
          f"{pv_s} | {rec['holm_adjusted_p']} | {rec['cleared_gain']} | "
          f"{rec['direction']} | {pt['a_acc']:.4f} | {pt['b_acc']:.4f} | {pt.get('method', 'paired')} |")
    A("")
    A("### Early-fact per-split secondary (synthetic 400 / natural 200, Holm m=5 each)")
    A("")
    for split in ("synthetic", "natural"):
        A(f"**{split}**")
        A("")
        A("| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | a acc | b acc |")
        A("|---|---|---|---|---|---|---|---|---|")
        for key, rec in res["fact_split_secondary"]["splits"][split].items():
            pt = rec["top1"]
            pv = pt.get("mcnemar_exact_p")
            pv_s = f"McNemar {pv}" if pv is not None else f"Fisher {pt.get('fisher_exact_p')}"
            A(f"| {rec['label']} | {pt['diff_pp']:+.2f} | "
              f"{_fmt_ci(pt['cluster_bootstrap_pooled_ci_pp'])} | {_fmt_ci(pt.get('task_bootstrap_ci_pp'))} | "
              f"{pv_s} | {rec['holm_adjusted_p']} | {rec['cleared_gain']} | "
              f"{pt['a_acc']:.4f} | {pt['b_acc']:.4f} |")
        A("")
    A("### Early-fact val-suite diagnostic (descriptive; not a verdict input)")
    A("")
    A("| key | a acc | b acc | diff pp | Holm p |")
    A("|---|---|---|---|---|")
    for key, rec in res["fact_val_diagnostic"]["comparisons"].items():
        pt = rec["top1"]
        A(f"| {rec['label']} | {pt['a_acc']:.4f} | {pt['b_acc']:.4f} | {pt['diff_pp']:+.2f} | "
          f"{rec['holm_adjusted_p']} |")
    A("")
    A("## Language-health family — `lm_block` BPB vs read-only E10 refs (NI margin +0.02 BPB; Holm m=4)")
    A("")
    A("| key | BPB(a) | BPB(b) | diff | block-bootstrap 95% CI | NI cleared | harm | paired rows | method |")
    A("|---|---|---|---|---|---|---|---|---|")
    for key, rec in res["lm_family"]["comparisons"].items():
        A(f"| {rec['label']} | {rec['bpb_a']:.5f} | {rec['bpb_b']:.5f} | {rec['mean_diff_bpb']:+.5f} | "
          f"{_fmt_ci(rec['ci_block_bootstrap'])} | {rec['cleared_non_inferior']} | {rec['harm']} | "
          f"{rec['paired_block_rows']} | {rec.get('method')} |")
    A("")
    A("### Paired in-bundle `lm_block` BPB contrasts (29-book paired block bootstrap)")
    A("")
    A("| key | diff BPB | block CI | task CI | n blocks |")
    A("|---|---|---|---|---|")
    for key, rec in res["lm_within_bundle"]["comparisons"].items():
        A(f"| {rec['label']} | {rec['mean_diff_bpb']:+.5f} | {_fmt_ci(rec['ci_block_bootstrap'])} | "
          f"{_fmt_ci(rec.get('task_bootstrap_ci'))} | {rec['n_blocks']} |")
    A("")
    A("### Per-arm `lm_block` BPB vs read-only e10-plain (retention)")
    A("")
    A("| arm | BPB | diff vs e10-plain | CI | NI cleared | harm | paired rows |")
    A("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        r = res["lm_vs_plain_all_arms"][arm]
        A(f"| `{arm}` | {r['bpb_arm']:.5f} | {r['lm_block_bpb_diff_vs_plain']:+.5f} | "
          f"{_fmt_ci(r['lm_block_ci'])} | {r['cleared_non_inferior']} | {r['lm_block_harm']} | "
          f"{r['lm_block_paired']} |")
    A("")
    A("## No-harm families vs read-only e10-plain (Holm m=4: the 4 new arms)")
    A("")
    for fam, recs in res["other_families_vs_plain"]["families"].items():
        A(f"- **{fam}**:")
        for arm, rec in recs.items():
            pt = rec["top1"]
            A(f"  - `{arm}`: acc {pt['a_acc']:.4f} vs plain {pt['b_acc']:.4f}, diff "
              f"{pt['diff_pp']:+.2f} pp, cluster CI {_fmt_ci(pt.get('cluster_bootstrap_pooled_ci_pp'))}, "
              f"Holm p {rec['holm_adjusted_p']}, harm={rec['harm']}, gain={rec['gain']} "
              f"({pt.get('method')})")
    A("")
    A("## Secondary — `recall_far` span-exact top-1 on the frozen 8k ruler (Holm m=3, floor >= 5%)")
    A("")
    A("| key | diff pp | cluster CI | task CI | McNemar/Fisher p | Holm p | cleared | harm |")
    A("|---|---|---|---|---|---|---|---|")
    for key, rec in res["recall_family_secondary"]["comparisons"].items():
        if rec.get("top1"):
            pt = rec["top1"]
            pv = pt.get("mcnemar_exact_p")
            pv_s = f"McNemar {pv}" if pv is not None else f"Fisher {pt.get('fisher_exact_p')}"
            A(f"| {rec['label']} | {pt['diff_pp']:+.2f} | {_fmt_ci(pt['cluster_bootstrap_pooled_ci_pp'])} | "
              f"{_fmt_ci(pt.get('task_bootstrap_ci_pp'))} | {pv_s} | {rec['holm_adjusted_p']} | "
              f"{rec['cleared_gain']} | {rec.get('harm')} |")
        else:
            po = rec["point_only"]
            A(f"| {rec['label']} | point only a={po['a_acc']:.4f} b={po['b_acc']:.4f} | n/a | n/a | n/a | n/a | False | n/a |")
    A("")
    A("## Forced-memory stress diagnostic (`e10b-cond-mem@forced_mem`, descriptive)")
    A("")
    st = res.get("forced_memory_stress")
    if st:
        A(f"- forced-mem ruler summaries: cloze_open {st['summaries']['cloze_open']['acc']:.4f}, "
          f"cloze_mc {st['summaries']['cloze_mc']['acc']:.4f}, recall_near "
          f"{st['summaries']['recall_near']['acc']:.4f}, recall_far "
          f"{st['summaries']['recall_far']['acc']:.4f}, lm_block BPB "
          f"{st['summaries']['lm_block']['bpb']:.5f} (standard plain-path BPB "
          f"{res['arms'][PRIMARY]['summaries']['lm_block']['bpb']:.5f})")
        lb = st["lm_block_forced_vs_standard"]
        A(f"- lm_block BPB forced vs standard: {lb['mean_diff_bpb']:+.5f} "
          f"CI {_fmt_ci(lb['ci'])} -> forced_harm={lb['forced_harm']}")
        for fam in NO_HARM_FAMILIES:
            r = st["families"][fam]["top1"]
            A(f"- {fam}: forced {r['a_acc']:.4f} vs standard {r['b_acc']:.4f}, diff "
              f"{r['diff_pp']:+.2f} pp, CI {_fmt_ci(r['cluster_bootstrap_pooled_ci_pp'])}, "
              f"Holm p {st['families'][fam]['holm_adjusted_p']}, harm={st['families'][fam]['harm']}")
        A(f"- attn mass on forced memory tokens: "
          f"{(st.get('attn_mass_on_memory') or {}).get('lm_block', {}).get('attn_mass_on_memory_mean')} "
          f"(lm_block)")
        A(f"- forced_memory_stress_harms_language: `{st['forced_memory_stress_harms_language']}` "
          f"— {st['reading']}")
    else:
        A("- not evaluated")
    A("")
    A("## Interface diagnostics (descriptive)")
    A("")
    for arm in ARMS:
        d = res["diagnostics"].get(arm) or {}
        for k in ("memory_test", "learned_test", "shuffled_eval_test", "memoff_test"):
            if k in d and d[k]:
                dd = d[k]
                A(f"- `{arm}` {k}: attn_last_L0 {dd.get('attn_last_L0', {}).get('mean')}, "
                  f"attn_last_L1 {dd.get('attn_last_L1', {}).get('mean')}, "
                  f"mem_norm {dd.get('mem_norm', {}).get('mean')}, "
                  f"mem_pair_cos {dd.get('mem_pair_cos', {}).get('mean')}, "
                  f"mem_consec_diff {dd.get('mem_consec_diff', {}).get('mean')}")
        ra = d.get("ruler_attn") or {}
        if ra:
            A(f"- `{arm}` ruler attn mass on memory tokens: " +
              ", ".join(f"{k}={v.get('attn_mass_on_memory_mean')}" for k, v in ra.items()))
    A("")
    A("## Retention guard")
    A("")
    for arm in ARMS:
        rg = res["retention_guard"][arm]
        A(f"- `{arm}`: healthy={rg['healthy']} lm_block_bpb_diff_vs_plain="
          f"{rg['lm_block_bpb_diff_vs_plain']:+.5f} CI {_fmt_ci(rg['lm_block_ci'])} "
          f"harm_families={rg['harm_families']}")
    A("")
    A("## Plug-in diagnostics (within-checkpoint; paired vs the arm's standard eval)")
    A("")
    if res["plugs"]:
        A("| arm@plug | mode | recall_far | lm_block BPB | lm_block diff vs std (CI) | attn mass (lm_block) |")
        A("|---|---|---|---|---|---|")
        for key, rec in res["plugs"].items():
            sm = rec["summaries"]
            at = (rec.get("attn_mass_on_memory") or {}).get("lm_block", {}).get("attn_mass_on_memory_mean")
            lb = rec.get("lm_block_std_vs_plug") or {}
            A(f"| `{key}` | {rec.get('mode')} | {sm['recall_far']['correct']}/{sm['recall_far']['n']} | "
              f"{sm['lm_block']['bpb']:.5f} | {lb.get('mean_diff_bpb')} {_fmt_ci(lb.get('ci'))} | {at} |")
    else:
        A("- none")
    A("")
    A("## Fast gate (pre-registered; E8/E10 gate convention)")
    A("")
    fg = res["fast_gate"]
    for k, v in fg["criteria"].items():
        A(f"- {k}: `{v}`")
    A(f"- all_objective_applied: `{fg.get('all_objective_applied')}`")
    for arm in ARMS:
        ga = fg["arms"][arm]
        A(f"  - `{arm}`: completed={ga['completed']} step={ga['step']} ce_ntp {ga['first_ce_ntp']} -> "
          f"{ga['tail_ce_ntp']} ce_fact {ga['first_ce_fact']} -> {ga['tail_ce_fact']}")
    A(f"- primary standard (plain path) lm_block BPB {fg.get('primary_standard_lm_block_bpb')} vs "
      f"E8 fast plain ref {fg.get('e8_plain_fast_ref_bpb')} + tol {fg.get('fast_bpb_tol')} and vs "
      f"E10 fast e10-plain {fg.get('e10_plain_fast_ref_bpb')} + tol")
    dgf = fg.get("fact_learnability_diagnostic") or {}
    if dgf.get("per_arm"):
        A("")
        A("### Fact-term learnability diagnostic (informational only; not a gate criterion)")
        A("")
        A(f"- draft criterion: `{dgf.get('original_draft_criterion')}`")
        for arm in ARMS:
            v = dgf["per_arm"].get(arm)
            if v:
                A(f"- `{arm}`: first {v['first']}, mean {v['mean']} (sd {v['sd']}), first25 "
                  f"{v['first25_mean']}, last25 {v['last25_mean']}, last {v['last']}, "
                  f"draft criterion met={v['draft_criterion_met']}")
        A("")
    A("")
    A("## Reading rules (pre-registered)")
    A("")
    A(res["falsification"]["rule"])
    A("")
    A("## Efficiency accounting (analytic; see `efficiency_spec`)")
    A("")
    eff = res["efficiency_spec"]
    A(f"- added params: bank {eff['bank_added_params']:,} + dedicated mem_pos "
      f"{eff['mem_pos_added_params']:,} = {eff['added_params_total']:,} "
      f"(E10b total {eff['e10b_total_params']:,}; read-only E10 param-plain total "
      f"{eff['e10_param_plain_total_params']:,} = {eff['e10_param_plain_ratio_of_e10b']}x of E10b)")
    A(f"- plain FLOPs/token (T=256): {eff['base_flops_per_token_T256']:,}; added memory-interface "
      f"FLOPs per nominal token: cond arms {eff['added_flops_per_nominal_token_cond']:,}, "
      f"always-on arms {eff['added_flops_per_nominal_token_always_on']:,} "
      f"({100*eff['added_flops_ratio_vs_base_cond']:.3f}% / "
      f"{100*eff['added_flops_ratio_vs_base_always_on']:.3f}% of base)")
    A("")
    return "\n".join(L) + "\n"


# ===================================================================== sanity (tiny CPU)
def _tiny_tasks():
    plan = e10.load_train_plan()
    return e10.train_tasks_for_step(plan, 0)


def _logits_max_diff(a, b):
    return float((a.float() - b.float()).abs().max())


def _flag(name, cond, detail, out, problems):
    ok = bool(cond)
    out["checks"][name] = {"ok": ok, "detail": detail}
    if not ok:
        problems.append(name)
    return ok


def sanity_cmd(args=None):
    t0 = time.time()
    dev = torch.device("cpu")
    out = {"schema": "plastic_8k_2l_e10c_sanity_v1", "created_utc": now_utc(), "card_e10c": CARD,
           "checks": {}}
    problems = []

    def chk(name, cond, detail=None):
        return _flag(name, cond, detail, out, problems)

    # 1) constants / params (analytic vs built, tiny)
    chk("constants", K_TOKENS == 8 and BANK_RANK == 64 and BANK_MAX_POS == 64 and
        BANK_ADDED_PARAMS == 227840 and MEM_POS_PARAMS == 3072 and ADDED_PARAMS == 230912 and
        TOTAL_PARAMS == 7017728 and DROPOUT_P == 0.5 and LAM_FACT == 0.01 and
        BUDGETS[FAST]["steps"] == 300 and BUDGETS[FULL]["steps"] == 34179 and
        BUDGETS[FULL]["tokens_total"] == 139997184 and SEED == 20261225 and
        DATA_SEED == 20261224,
        {"added": ADDED_PARAMS, "total": TOTAL_PARAMS})
    counts = {}
    for arm in ARMS:
        m, b, cfg = build_model(arm, tiny=True, seed=SEED, device=dev)
        n = int(sum(p.numel() for p in m.parameters()) + sum(p.numel() for p in b.parameters()))
        an = analytic_param_breakdown(arm, tiny=True)["total"]
        counts[arm] = {"built": n, "analytic": an, "bank": int(b.num_params()),
                       "mem_pos": int(m.mem_pos.numel())}
    chk("params_tiny_match_analytic", all(v["built"] == v["analytic"] for v in counts.values()), counts)

    g = torch.Generator().manual_seed(0)

    # 2) position fix: dedicated mem_pos; query keeps plain positions; no shift/drop
    m, b, cfg = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    q = torch.randint(0, VOCAB, (2, 10), generator=g)
    q[1, 6:] = 0
    ql = torch.tensor([10, 6])
    T = int(q.shape[1])
    with torch.no_grad():
        mm_ = torch.randn(2, K_TOKENS, int(cfg["d_model"]), generator=g) * 0.1
        lg_mem, st_mem = forward_with_memory(m, mm_, q, ql, want_attn=True)
        chk("forward_with_memory_shape", tuple(lg_mem.shape) == (2, K_TOKENS + T, VOCAB),
            {"shape": list(lg_mem.shape)})
        # hook: blocks[0] input must be [mem + mem_pos, tok_emb(q) + pos_emb(0..T-1)] exactly
        captured = {}
        h = m.blocks[0].register_forward_pre_hook(lambda mod, inp: captured.setdefault("x", inp[0].detach().clone()))
        _ = forward_with_memory(m, mm_, q, ql)
        h.remove()
        xin = captured["x"]
        exp_mem = mm_ + m.mem_pos.unsqueeze(0)
        exp_q = m.tok_emb(q) + m.pos_emb(torch.arange(T)).unsqueeze(0)
        d_mem_in = float((xin[:, :K_TOKENS] - exp_mem).abs().max())
        d_q_in = float((xin[:, K_TOKENS:] - exp_q).abs().max())
        chk("blocks_input_query_plain_positions", d_q_in < 1e-6,
            {"max_diff_query_slice_vs_tokemb_plus_posemb_0_T-1": d_q_in})
        chk("blocks_input_memory_mem_pos", d_mem_in < 1e-6,
            {"max_diff_memory_slice_vs_mem_plus_mem_pos": d_mem_in})
        chk("no_query_token_dropped", int(xin.shape[1]) == K_TOKENS + T, {"forward_len": int(xin.shape[1])})
        # T=256 boundary: forward length K + 256 = 264
        q256 = torch.randint(0, VOCAB, (1, CTX), generator=g)
        mm256 = torch.randn(1, K_TOKENS, int(cfg["d_model"]), generator=g) * 0.1
        lg256 = forward_with_memory(m, mm256, q256, torch.tensor([CTX]))
        chk("forward_length_ctx_boundary", tuple(lg256.shape) == (1, K_TOKENS + CTX, VOCAB)
            and K_TOKENS + CTX <= CTX + K_TOKENS, {"shape": list(lg256.shape)})
        # disjoint-position checks via the blocks[0] input hook (a +constant perturbation is
        # in the LayerNorm null space, so use a random-direction perturbation):
        dlt = torch.randn(K_TOKENS, int(cfg["d_model"]), generator=g) * 0.5
        m_mp = copy.deepcopy(m)
        with torch.no_grad():
            m_mp.mem_pos += dlt
        cap_mp = {}
        h2 = m_mp.blocks[0].register_forward_pre_hook(lambda mod, inp: cap_mp.setdefault("x", inp[0].detach().clone()))
        _ = forward_with_memory(m_mp, mm_, q, ql)
        h2.remove()
        # memory slice must NOT depend on pos_emb rows 0..K-1; query slice must NOT depend on mem_pos
        m_pe = copy.deepcopy(m)
        with torch.no_grad():
            m_pe.pos_emb.weight[:K_TOKENS] += dlt
        cap_pe = {}
        h3 = m_pe.blocks[0].register_forward_pre_hook(lambda mod, inp: cap_pe.setdefault("x", inp[0].detach().clone()))
        _ = forward_with_memory(m_pe, mm_, q, ql)
        h3.remove()
        d_mem_pe = float((cap_pe["x"][:, :K_TOKENS] - xin[:, :K_TOKENS]).abs().max())
        d_q_pe = float((cap_pe["x"][:, K_TOKENS:] - xin[:, K_TOKENS:]).abs().max())
        d_mem_mp = float((cap_mp["x"][:, :K_TOKENS] - xin[:, :K_TOKENS]).abs().max())
        d_q_mp = float((cap_mp["x"][:, K_TOKENS:] - xin[:, K_TOKENS:]).abs().max())
        chk("pos_emb_rows_0_K_do_not_affect_memory_tokens", d_mem_pe == 0.0 and d_q_pe > 1e-4,
            {"max_diff_memory_slice": d_mem_pe, "max_diff_query_slice": d_q_pe})
        chk("mem_pos_changes_memory_only", d_mem_mp > 1e-4 and d_q_mp == 0.0,
            {"max_diff_memory_slice": d_mem_mp, "max_diff_query_slice": d_q_mp})
        with torch.no_grad():
            lg_mp = forward_with_memory(m_mp, mm_, q, ql)
        d_mp = _logits_max_diff(lg_mp, lg_mem)
        chk("mem_pos_changes_memory_forward", d_mp > 1e-4, {"max_diff": d_mp})
        # the plain path never touches mem_pos: plain forward invariant to mem_pos perturbation
        lg_plain_0 = m.forward_chunk(q, state=None)[0]
        lg_plain_1 = m_mp.forward_chunk(q, state=None)[0]
        d_pin = _logits_max_diff(lg_plain_0, lg_plain_1)
        chk("plain_path_ignores_mem_pos", d_pin == 0.0, {"max_diff": d_pin})
        # manual attention replica == plain forward
        xx = m.drop(m.tok_emb(q) + m.pos_emb(torch.arange(T)).unsqueeze(0))
        for blk in m.blocks:
            xx, _p = e10.block_with_attn(blk, xx)
        lg_man = m.head(m.ln_f(xx))
        d_att = _logits_max_diff(lg_plain_0, lg_man)
        chk("manual_attention_replica_matches_forward", d_att < 1e-4, {"max_diff": d_att})

    # 3) no-additive-path: zero qkv => memory has zero effect; memory effect at init
    m0 = copy.deepcopy(m)
    with torch.no_grad():
        for blk in m0.blocks:
            blk.qkv.weight.zero_()
        lg_plain0 = m0.forward_chunk(q, state=None)[0]
        lg_mem0 = forward_with_memory(m0, mm_, q, ql)
    d0 = max(_logits_max_diff(lg_mem0[0, K_TOKENS:K_TOKENS + T], lg_plain0[0]),
             _logits_max_diff(lg_mem0[1, K_TOKENS:K_TOKENS + 6], lg_plain0[1, :6]))
    chk("no_additive_readout_zero_qkv_equivalence", d0 < 1e-6, {"max_diff": d0})
    d1 = _logits_max_diff(lg_mem[0, K_TOKENS:K_TOKENS + T], lg_plain_0[0])
    chk("memory_changes_query_logits_at_init", d1 > 1e-7, {"max_diff": d1})
    chk("attn_stats_present", len(st_mem) == 2 and all("last" in s and "qmean" in s for s in st_mem),
        {"layers": len(st_mem), "last_L0": float(st_mem[0]["last"].mean())})

    # 4) taskbed (frozen E10 plan/suites) + objective linearity + write/read separation
    win = p8.load_windows()
    boundaries = _read_json(p8.BOUNDARIES_PATH)["boundaries"]
    book_start = {int(bk["book_id"]): int(bk["tok_start"]) for bk in boundaries}
    mm_tr = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    plan = e10.load_train_plan()
    tasks0 = _tiny_tasks()
    suites = {s: e10.load_suite(s) for s in ("val", "test")}
    chk("suite_counts", len(suites["test"]) == 600 and len(suites["val"]) == 300,
        {s: len(suites[s]) for s in suites})
    for arm in (PRIMARY, POSFIX):
        lin = {}
        for lam in (0.0, 0.01, 0.1, 1.0):
            m2_, b2_, _ = build_model(arm, tiny=True, seed=SEED, device=dev)
            loss, info = e10c_step_loss(m2_, b2_, mm_tr, win["steps_data"][0], book_start,
                                        tasks0, dev, arm, step=0, lam_fact=lam)
            lin[str(lam)] = abs(float(loss.detach()) - info["ce_ntp"] - lam * info["ce_fact"])
        chk(f"objective_linear_in_lam_fact_{arm}", all(v < 1e-4 for v in lin.values()), lin)
    m2_, b2_, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    A, M = _a_embeddings(m2_, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
    chk("writer_input_detached", (not A.requires_grad) and bool(M.any()) and bool((~M).any()),
        {"requires_grad": bool(A.requires_grad), "mask_true": int(M.sum())})
    mem_chk = write_memory(m2_, b2_, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
    g_tok = torch.autograd.grad(mem_chk.sum(), m2_.tok_emb.weight, allow_unused=True)[0]
    chk("write_path_isolated_from_tok_emb", g_tok is None,
        {"grad_to_tok_emb": None if g_tok is None else float(g_tok.abs().max())})
    # conditional arm: CE_ntp only -> bank/mem_pos no gradient; full step -> all writer+mem_pos grads
    m2_.zero_grad(set_to_none=True); b2_.zero_grad(set_to_none=True)
    loss_ntp, info_ntp = e10c_step_loss(m2_, b2_, mm_tr, win["steps_data"][0], book_start,
                                        tasks0, dev, PRIMARY, lam_fact=0.0, want_diag=True)
    loss_ntp.backward()
    g_bank_ntp = [0.0 if p.grad is None else float(p.grad.abs().max()) for p in b2_.parameters()]
    g_mempos_ntp = 0.0 if m2_.mem_pos.grad is None else float(m2_.mem_pos.grad.abs().max())
    g_backbone_ntp = [0.0 if p.grad is None else float(p.grad.abs().max())
                      for n_, p in m2_.named_parameters() if n_ != "mem_pos"]
    chk("cond_ntp_only_no_writer_mempos_gradient", max(g_bank_ntp) == 0.0 and g_mempos_ntp == 0.0,
        {"bank": g_bank_ntp, "mem_pos": g_mempos_ntp})
    chk("cond_ntp_only_trains_plain_backbone", all(x > 0 for x in g_backbone_ntp),
        {"n_backbone_params": len(g_backbone_ntp)})
    chk("cond_step_reports_no_ntp_memory", info_ntp.get("ntp_memory_applied") == 0 and
        info_ntp.get("mem_ntp_norm") == 0.0,
        {"ntp_memory_applied": info_ntp.get("ntp_memory_applied"), "mem_ntp_norm": info_ntp.get("mem_ntp_norm")})
    m2_.zero_grad(set_to_none=True); b2_.zero_grad(set_to_none=True)
    loss_f, info_f = e10c_step_loss(m2_, b2_, mm_tr, win["steps_data"][0], book_start,
                                    tasks0, dev, PRIMARY, lam_fact=1.0, lam_ntp=0.0, want_diag=True)
    loss_f.backward()
    g_bank_f = [0.0 if p.grad is None else float(p.grad.abs().max()) for p in b2_.parameters()]
    g_mempos_f = 0.0 if m2_.mem_pos.grad is None else float(m2_.mem_pos.grad.abs().max())
    g_backbone_f = [0.0 if p.grad is None else float(p.grad.abs().max())
                    for n_, p in m2_.named_parameters() if n_ != "mem_pos"]
    a_only = [t for t in tasks0[0]["a_ids"]
              if t not in set(tasks0[0]["q_ids"]) and t not in set(tasks0[0]["cand_ids"])]
    row_grads = [float(m2_.tok_emb.weight.grad[t].abs().max()) for t in a_only] if a_only else []
    chk("ce_fact_trains_all_writer_params_and_mempos",
        all(g > 0 for g in g_bank_f) and len(g_bank_f) == 7 and g_mempos_f > 0,
        {"bank_grads": g_bank_f, "mem_pos_grad": g_mempos_f})
    chk("ce_fact_trains_backbone", all(g > 0 for g in g_backbone_f),
        {"n_backbone_params_with_grad": len(g_backbone_f)})
    chk("early_segment_only_token_rows_zero_grad", len(a_only) > 0 and max(row_grads) == 0.0,
        {"n_a_only_tokens": len(a_only), "max_row_grad": max(row_grads) if row_grads else None})
    chk("train_diag_present", info_f.get("mem_norm", 0) > 0 and "attn_mass_mem_last_L0" in info_f,
        {k: info_f.get(k) for k in ("mem_norm", "mem_task_diff", "mem_ntp_norm",
                                    "attn_mass_mem_last_L0", "attn_mass_mem_last_L1")})

    # 5) dropout (deterministic mask, 50% rate, null memory = zeros, eval off)
    msk_a = ntp_dropout_mask(7)
    msk_b = ntp_dropout_mask(7)
    msk_c = ntp_dropout_mask(8)
    rate300 = float(np.mean([ntp_dropout_mask(s).mean() for s in range(300)]))
    chk("dropout_mask_deterministic", bool(np.array_equal(msk_a, msk_b)), {"mask7": msk_a.tolist()})
    chk("dropout_mask_varies_by_step", not bool(np.array_equal(msk_a, msk_c)), {"mask7": msk_a.tolist(), "mask8": msk_c.tolist()})
    chk("dropout_rate_50pct_over_300_steps", abs(rate300 - 0.5) <= 0.07, {"mean_null_frac": rate300})
    s_none = next((s for s in range(200) if not ntp_dropout_mask(s).any()), None)
    s_some = next((s for s in range(200) if ntp_dropout_mask(s).any()), None)
    md_, bd_, _ = build_model(DROPOUT, tiny=True, seed=SEED, device=dev)
    mp_, bp_, _ = build_model(POSFIX, tiny=True, seed=SEED, device=dev)
    with torch.no_grad():
        _, i_d0 = e10c_step_loss(md_, bd_, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                                 DROPOUT, step=int(s_none))
        _, i_p0 = e10c_step_loss(mp_, bp_, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                                 POSFIX, step=0)
        _, i_d1 = e10c_step_loss(md_, bd_, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                                 DROPOUT, step=int(s_some))
    chk("dropout_all_keep_step_equals_posfix", abs(i_d0["ce_ntp"] - i_p0["ce_ntp"]) < 1e-6,
        {"ce_ntp_dropout_nokeep": i_d0["ce_ntp"], "ce_ntp_posfix": i_p0["ce_ntp"], "step": int(s_none)})
    chk("dropout_applied_step_differs", abs(i_d1["ce_ntp"] - i_p0["ce_ntp"]) > 1e-6,
        {"ce_ntp_dropout_some": i_d1["ce_ntp"], "ce_ntp_posfix": i_p0["ce_ntp"],
         "step": int(s_some), "drop_frac": i_d1.get("ntp_drop_frac")})
    chk("dropout_step_diag_reports_fraction", "ntp_drop_frac" in i_d1 and "ntp_drop_frac" in i_d0,
        {"s_none": i_d0.get("ntp_drop_frac"), "s_some": i_d1.get("ntp_drop_frac")})

    # 6) init equality across arms (full-size, bitwise) + parent equality
    mf = {}
    for arm in ARMS:
        mm_, bb_, cc_ = build_model(arm, tiny=False, seed=SEED, device=dev)
        mf[arm] = (mm_, bb_)
    ref_plain, _cfg_ref = m2.build_model("2l-p0", tiny=False, seed=SEED, device=dev)
    eq_bb = all(all(torch.equal(mf[a][0].state_dict()[k], mf[PRIMARY][0].state_dict()[k])
                    for k in mf[PRIMARY][0].state_dict() if k != "mem_pos")
                for a in ARMS)
    eq_mp = all(torch.equal(mf[a][0].mem_pos, mf[PRIMARY][0].mem_pos) for a in ARMS)
    eq_bank = all(all(torch.equal(mf[a][1].state_dict()[k], mf[PRIMARY][1].state_dict()[k])
                      for k in mf[PRIMARY][1].state_dict()) for a in ARMS)
    eq_parent = all(torch.equal(mf[PRIMARY][0].state_dict()[k], ref_plain.state_dict()[k])
                    for k in ref_plain.state_dict())
    chk("init_equality_backbones", bool(eq_bb), {"bitwise_4_arms": bool(eq_bb)})
    chk("init_equality_mem_pos", bool(eq_mp), {"bitwise_4_arms": bool(eq_mp)})
    chk("init_equality_banks", bool(eq_bank), {"bitwise_4_arms": bool(eq_bank)})
    chk("backbone_equals_m2_2l_p0", bool(eq_parent), {"bitwise": bool(eq_parent)})
    full_counts = {a: {"params": int(sum(p.numel() for p in mf[a][0].parameters()) +
                                     sum(p.numel() for p in mf[a][1].parameters())),
                       "analytic": analytic_param_breakdown(a)["total"],
                       "added": analytic_param_breakdown(a)["added_vs_plain"]} for a in ARMS}
    chk("params_full_match_analytic", all(v["params"] == v["analytic"] == 7017728 for v in full_counts.values())
        and all(v["added"] == 230912 for v in full_counts.values()), full_counts)
    # seed-change verification: E10c code at BASE_SEED == read-only E10b parent init bitwise;
    # E10c at SEED (20261225) differs; E10b module default seed unchanged.
    import plastic_8k_2l_e10b as e10b
    e10b_m, e10b_b, _ = e10b.build_model(PRIMARY, tiny=False, seed=BASE_SEED, device=dev)
    dig_e10b = init_digest(e10b_m, e10b_b)
    m24, b24, _ = build_model(PRIMARY, tiny=False, seed=BASE_SEED, device=dev)
    dig_c24 = init_digest(m24, b24)
    dig_c25 = init_digest(mf[PRIMARY][0], mf[PRIMARY][1])
    sd_c = mf[PRIMARY][0].state_dict()
    sd_b = e10b_m.state_dict()
    maxdiff = max(float((sd_c[k].detach() - sd_b[k].detach()).abs().max())
                  for k in sorted(sd_c) if k in sd_b and sd_c[k].is_floating_point())
    chk("parent_e10b_seed_default_unchanged", int(e10b.SEED) == BASE_SEED and int(e10b.DATA_SEED) == DATA_SEED,
        {"e10b_SEED": int(e10b.SEED), "e10b_DATA_SEED": int(e10b.DATA_SEED)})
    chk("e10c_code_at_base_seed_equals_e10b_init", dig_c24 == dig_e10b and dig_e10b == E10B_INIT_DIGEST_20261224,
        {"e10c_at_20261224": dig_c24, "e10b_at_20261224": dig_e10b,
         "pinned": E10B_INIT_DIGEST_20261224})
    chk("e10c_seed_20261225_init_differs_and_matches_pin", dig_c25 != dig_e10b and maxdiff > 1e-4,
        {"e10c_at_20261225": dig_c25, "e10b_at_20261224": dig_e10b, "max_abs_diff": maxdiff})

    # 7) checkpoint roundtrip (tiny) incl. mem_pos
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "ck.pt"
        mm_, bb_, cc_ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
        save_ckpt_e10c(cp, mm_, bb_, None, {"completed": True, "step": 0}, cc_)
        m3, b3, c3, ck3 = load_model_from_ckpt(cp, device=dev)
        with torch.no_grad():
            l1 = forward_with_memory(mm_, write_memory(mm_, bb_, [tasks0[0]["a_ids"]]), q[:1],
                                     torch.tensor([T]))
            l2 = forward_with_memory(m3, write_memory(m3, b3, [tasks0[0]["a_ids"]]), q[:1],
                                     torch.tensor([T]))
        d_ck = _logits_max_diff(l1, l2)
        chk("ckpt_roundtrip_bitwise", d_ck < 1e-7 and torch.equal(mm_.mem_pos, m3.mem_pos),
            {"max_diff": d_ck})

    # 8) ruler scorer parity + mode mapping
    tasks_dev, meta, by_fam, tsha = p8.load_dev_tasks()
    t0_cloze = by_fam["cloze_open"][0]
    sc_plain = p8.StreamScorer(m, dev, plug=None, use_amp=False)
    sc_plain_b = E10cRulerScorer(m, None, dev, mode="plain", use_amp=False)
    pos = [len(t0_cloze["prompt_ids"]) - 1]
    d_sc = float(np.abs(sc_plain.logprobs_at(t0_cloze["prompt_ids"], pos)[0] -
                        sc_plain_b.logprobs_at(t0_cloze["prompt_ids"], pos)[0]).max())
    chk("ruler_scorer_plain_parity", d_sc < 1e-5, {"max_diff": d_sc})
    seq = [((i * 37) % (VOCAB - 1)) + 1 for i in range(300)]
    sc_mem = E10cRulerScorer(m, b, dev, mode="mem", use_amp=False)
    p0m = sc_mem.logprobs_at(seq[:200], [10])[0]
    p0p = sc_plain.logprobs_at(seq[:200], [10])[0]
    p1m = sc_mem.logprobs_at(seq, [280])[0]
    p1p = sc_plain.logprobs_at(seq, [280])[0]
    chk("ruler_mem_first_chunk_plain", float(np.abs(p0m - p0p).max()) < 1e-5,
        {"max_diff": float(np.abs(p0m - p0p).max())})
    chk("ruler_mem_later_chunk_uses_interface", float(np.abs(p1m - p1p).max()) > 1e-6,
        {"max_diff": float(np.abs(p1m - p1p).max())})
    sc_sh = E10cRulerScorer(m, b, dev, mode="shuffled", use_amp=False)
    p1_sh = sc_sh.logprobs_at(seq, [280], shuffle_ids=seq)[0]
    chk("ruler_shuffled_same_source_equals_mem", float(np.abs(p1m - p1_sh).max()) < 1e-6,
        {"max_diff": float(np.abs(p1m - p1_sh).max())})
    mm_map = {arm: (ruler_mode_for(arm, None), [ruler_mode_for(arm, pl) for pl in RULER_PLUGS[arm]])
              for arm in ARMS}
    chk("ruler_mode_mapping", mm_map[PRIMARY][0] == "plain" and mm_map[SHUFFLED][0] == "plain"
        and mm_map[DROPOUT][0] == "mem" and mm_map[POSFIX][0] == "mem"
        and ruler_mode_for(PRIMARY, "forced_mem") == "mem"
        and all(ruler_mode_for(a, "memoff") == "plain" for a in ARMS), mm_map)

    # 9) fact-eval modes (tiny; first 8 test tasks)
    small = suites["test"][:8]
    mm_val = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    tok = e10.tokenizer()
    for mode, arm_ in (("memory", PRIMARY), ("memoff", PRIMARY), ("shuffled_eval", PRIMARY),
                       ("learned", SHUFFLED), ("memory", DROPOUT), ("memory", POSFIX),
                       ("memoff", DROPOUT)):
        mmo, bbo, _ = build_model(arm_, tiny=True, seed=SEED, device=dev)
        ev = _fact_eval_suite(mmo, bbo, small, mode, arm_, dev, tok, mm_val, amp=False)
        ok_m = (len(ev["rows"]) == 8 and all(r["correct"] in (0, 1) for r in ev["rows"]) and
                all(math.isfinite(r["nll_cand"]) for r in ev["rows"]))
        chk(f"fact_eval_mode_{arm_}_{mode}", ok_m, ev["summary"])

    # 10) 2-step trajectory (tiny) + arm divergence
    def two_steps(arm):
        m_, b_, c_ = build_model(arm, tiny=True, seed=SEED, device=dev)
        ps = list(m_.parameters()) + list(b_.parameters())
        opt = torch.optim.AdamW(ps, lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
        losses = []
        for s in (0, 1):
            opt.zero_grad(set_to_none=True)
            ts = e10.train_tasks_for_step(plan, s)
            loss, info = e10c_step_loss(m_, b_, mm_tr, win["steps_data"][s], book_start, ts, dev,
                                        arm, step=s)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, p8.GRAD_CLIP)
            opt.step()
            losses.append(float(loss.detach()))
        return m_, b_, losses

    tr = {arm: two_steps(arm) for arm in ARMS}
    chk("training_trajectory_finite_all_arms",
        all(math.isfinite(x) for arm in ARMS for x in tr[arm][2]),
        {arm: tr[arm][2] for arm in ARMS})
    div_bank = max(float((a.detach() - bb.detach()).abs().max())
                   for a, bb in zip(tr[PRIMARY][1].parameters(), tr[SHUFFLED][1].parameters()))
    div_bank2 = max(float((a.detach() - bb.detach()).abs().max())
                    for a, bb in zip(tr[PRIMARY][1].parameters(), tr[POSFIX][1].parameters()))
    chk("arms_diverge_after_2_steps", div_bank > 1e-6 and div_bank2 > 1e-6,
        {"bank_primary_vs_shuffled": div_bank, "bank_primary_vs_posfix": div_bank2})

    out["problems"] = problems
    out["all_ok"] = len(problems) == 0
    out["elapsed_s"] = round(time.time() - t0, 1)
    ART.mkdir(parents=True, exist_ok=True)
    SANITY_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[e10c-sanity] all_ok={out['all_ok']} problems={problems} ({out['elapsed_s']}s)", flush=True)
    return out


# ===================================================================== leakage audit
def leakage_cmd(args=None):
    """16-token shingle leakage audit of the frozen early-fact task streams (identical frozen
    plan/suites as E10) -> runs/plastic_8k_2l_e10c/leakage_e10c.json."""
    t0 = time.time()
    sh = p8.heldout_shingles()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    vm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    plan = e10.load_train_plan()
    steps = int(plan["steps"])
    n_train = hit_train = tail_hits = gap_bad = 0
    for s in range(steps):
        ts = e10.train_tasks_for_step(plan, s)
        for slot, t in enumerate(ts):
            off = int((plan["syn"] if slot == 0 else plan["nat"])["filler_off"][s])
            a = [int(x) for x in t["a_ids"]]
            b = [int(x) for x in np.asarray(mm[off:off + EARLY_GAP], dtype=np.int64)]
            q = [int(x) for x in t["q_ids"]]
            full = a + b + q
            if e10._seq_hits(sh, full):
                hit_train += 1
            tail = full[-CTX:]
            cset = set(int(c) for c in t["cand_ids"])
            if any(int(x) in cset for x in tail):
                tail_hits += 1
            if not (len(b) + len(q) >= CTX and len(a) <= len(full) - CTX):
                gap_bad += 1
            n_train += 1
        if (s + 1) % 10000 == 0:
            print(f"[e10c-leak] train streams {s + 1}/{steps} hits={hit_train} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    suite = e10.load_suite("val") + e10.load_suite("test")
    n_suite = len(suite)
    suite_heldout_hits = 0
    qa = {}
    aq_shingle_counts = {}
    for t in suite:
        a_ids = [int(x) for x in t["a_ids"]]
        q_ids = [int(x) for x in t["q_ids"]]
        b = [int(x) for x in np.asarray(vm[t["filler_off"]:t["filler_off"] + EARLY_GAP], dtype=np.int64)] \
            if t.get("filler_stream", "val") == "val" else []
        if e10._seq_hits(sh, a_ids + b + q_ids):
            suite_heldout_hits += 1
        arr = np.asarray(a_ids + q_ids, dtype=np.uint64)
        if len(arr) >= p8.SHINGLE_K:
            hs = p8.window_hashes(arr, p8.SHINGLE_K).tolist()
            aq_shingle_counts[t["id"]] = len(hs)
            for h in hs:
                qa.setdefault(h, []).append(t["id"])
        else:
            aq_shingle_counts[t["id"]] = 0
    qs = np.fromiter(qa.keys(), dtype=np.uint64, count=len(qa))
    qs.sort()
    matched_vals = set()
    CH = 4_000_000
    for start in range(0, len(mm), CH):
        end = min(len(mm), start + CH + p8.SHINGLE_K)
        arr = np.asarray(mm[start:end], dtype=np.uint64)
        if len(arr) < p8.SHINGLE_K:
            continue
        h = p8.window_hashes(arr, p8.SHINGLE_K)
        idx = np.clip(np.searchsorted(qs, h), 0, len(qs) - 1)
        m = qs[idx] == h
        if m.any():
            matched_vals.update(np.unique(h[m]).tolist())
    task_matches = {}
    for hv in matched_vals:
        for tid in qa[int(hv)]:
            task_matches[tid] = task_matches.get(tid, 0) + 1
    max_frac = 0.0
    n_half = 0
    for tid, k in task_matches.items():
        tot = aq_shingle_counts.get(tid, 0)
        if tot > 0:
            frac = k / tot
            max_frac = max(max_frac, frac)
            if frac >= 0.5:
                n_half += 1
    tasks_dev, meta, by_fam, tsha = p8.load_dev_tasks()
    dev_sh = set()
    for t in tasks_dev:
        if t["family"] == "lm_block":
            seq = t["ids"]
        elif t["family"].startswith("recall"):
            seq = t["ids"] + t["answer_ids"]
        elif t["family"] == "cloze_open":
            seq = t["prompt_ids"] + t["answer_ids"]
        else:
            seq = t["prompt_ids"]
        arr = np.asarray(seq, dtype=np.uint64)
        if len(arr) >= p8.SHINGLE_K:
            dev_sh.update(p8.window_hashes(arr, p8.SHINGLE_K).tolist())
    ds = np.fromiter(dev_sh, dtype=np.uint64, count=len(dev_sh))
    ds.sort()
    idx = np.clip(np.searchsorted(ds, qs), 0, len(ds) - 1)
    suite_dev_overlap = int((ds[idx] == qs).sum())
    leak = {
        "schema": "plastic_8k_2l_e10c_leakage_v1", "created_utc": now_utc(), "card_e10c": CARD,
        "shingle_k": p8.SHINGLE_K, "n_heldout_shingles": int(len(sh)),
        "train_plan_streams_checked": int(n_train),
        "train_plan_streams_with_heldout_shingle": int(hit_train),
        "train_plan_tail_candidate_hits": int(tail_hits),
        "train_plan_gap_violations": int(gap_bad),
        "suite_tasks_checked": int(n_suite),
        "suite_streams_with_heldout_shingle": int(suite_heldout_hits),
        "suite_streams_with_heldout_shingle_note": "expected high: the eval suites are drawn "
            "from the frozen held-out corpus_v2 val split (val.bin) by design; they are "
            "eval-only and never trained on",
        "suite_aq_shingles_checked": int(len(qs)),
        "suite_aq_train_bin_matching_shingles": int(len(matched_vals)),
        "suite_aq_train_bin_tasks_touched": int(len(task_matches)),
        "suite_aq_max_task_shingle_match_fraction_in_train_bin": round(float(max_frac), 4),
        "suite_aq_tasks_half_covered_in_train_bin": int(n_half),
        "suite_aq_dev_ruler_overlapping_shingles": int(suite_dev_overlap),
        "suite_aq_dev_ruler_note": "common-English 16-gram boilerplate overlap with the frozen "
                                   "dev-ruler task sequences (eval-vs-eval; no task is shared)",
        "ntp_windows_source": "frozen parent plan (runs/gs8k_dev/windows.json), full prefix "
                              "verified 0 hits by the read-only parent/E8 leakage audit "
                              "(runs/plastic_8k_2l/leakage_2l.json, sha-checked)",
        "parent_leakage_sha256": sha_or_none(p8.LEAKAGE_PATH),
        "e10_leakage_sha256": sha_or_none(e10.LEAK_PATH),
        "elapsed_s": round(time.time() - t0, 1),
    }
    LEAK_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEAK_PATH.write_text(json.dumps(_jsonable(leak), indent=1), encoding="utf-8")
    bad = bool(hit_train or tail_hits or gap_bad or n_half > 0)
    print(f"[e10c-leak] train {hit_train}/{n_train} tail={tail_hits} gap={gap_bad}; suite "
          f"{n_suite} heldout_streams={suite_heldout_hits} train_bin_match_shingles="
          f"{len(matched_vals)} tasks_touched={len(task_matches)} "
          f"max_frac={leak['suite_aq_max_task_shingle_match_fraction_in_train_bin']} "
          f"dev_overlap_shingles={suite_dev_overlap} ({leak['elapsed_s']}s)", flush=True)
    if bad:
        raise RuntimeError(f"E10b leakage/gap audit failed: {leak}")
    return leak


# ===================================================================== audit
def check_parents() -> dict:
    out = {"schema": "e10c_parents_v1", "card_e10c": CARD, "files": {}, "optional_files": {},
           "e10b_fast_checkpoints": {}, "ok": True, "problems": [], "warnings": []}
    for relp, sha_exp in PARENT_SHA256.items():
        got = sha_or_none(ROOT / relp)
        ok = (got == sha_exp)
        out["files"][relp] = {"expected": sha_exp, "got": got, "ok": bool(ok)}
        if not ok:
            out["problems"].append(f"parent hash mismatch {relp}: {got} != {sha_exp}")
    # E10b optional fast artifacts: checked when present locally; absent in the rental bundle
    n_opt_present = 0
    for relp, sha_exp in E10B_OPTIONAL_SHA256.items():
        got = sha_or_none(ROOT / relp)
        if got is None:
            out["optional_files"][relp] = {"expected": sha_exp, "got": None, "ok": None}
            continue
        n_opt_present += 1
        ok = (got == sha_exp)
        out["optional_files"][relp] = {"expected": sha_exp, "got": got, "ok": bool(ok)}
        if not ok:
            out["problems"].append(f"E10b optional artifact hash mismatch {relp}: {got} != {sha_exp}")
    out["optional_files_present"] = int(n_opt_present)
    # E10b fast checkpoints: verify checkpoint bytes against the sha256 recorded in the pinned
    # E10b train.json (seed-20261224 trained artifacts; absent in the rental bundle)
    for arm, relp in E10B_FAST_CKPT_REL.items():
        p = ROOT / relp
        train_p = ROOT / f"runs/plastic_8k_2l_e10b/fast/{arm}/train.json"
        if not p.exists() or not train_p.exists():
            out["e10b_fast_checkpoints"][arm] = {"present": False, "ok": None}
            continue
        tr = _read_json(train_p)
        got = sha_or_none(p)
        ok = bool(got == tr.get("ckpt_sha256") and int(tr.get("seed", -1)) == BASE_SEED)
        out["e10b_fast_checkpoints"][arm] = {
            "present": True, "ok": ok, "seed": int(tr.get("seed", -1)),
            "ckpt_sha256": got, "train_json_ckpt_sha256": tr.get("ckpt_sha256")}
        if not ok:
            out["problems"].append(f"E10b fast checkpoint mismatch {arm}: {got} != {tr.get('ckpt_sha256')}")
    out["ok"] = len(out["problems"]) == 0
    return out


def check_frozen() -> dict:
    out = {"schema": "e10b_frozen_v1", "card_e10c": CARD, "files": {}, "ok": True, "problems": []}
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


def audit_cmd(args=None):
    t0 = time.time()
    out = {"schema": "plastic_8k_2l_e10c_audit_v1", "created_utc": now_utc(), "card_e10c": CARD,
           "objective": OBJECTIVE_SPEC, "interface_spec": interface_spec(),
           "efficiency_spec": efficiency_spec()}
    problems = []

    def chk(cond, msg):
        if not cond:
            problems.append(msg)
        return bool(cond)

    dev = torch.device("cpu")
    plan_meta = _read_json(PLAN_META) if PLAN_META.exists() else None
    # ---- 1) constants ----
    out["constants"] = {
        "lam_fact": LAM_FACT, "k_tokens": K_TOKENS, "bank_rank": BANK_RANK,
        "bank_max_pos": BANK_MAX_POS, "bank_added_params": BANK_ADDED_PARAMS,
        "mem_pos_params": MEM_POS_PARAMS, "added_params": ADDED_PARAMS,
        "total_params": TOTAL_PARAMS, "mem_pos_init_std": MEM_POS_INIT_STD,
        "dropout_p": DROPOUT_P, "dropout_rng": DROPOUT_RNG_SCHEME,
        "early_gap": EARLY_GAP, "mem_ctx": MEM_CTX, "tokens_per_step": TOKENS_PER_STEP,
        "ntp_slots": NTP_SLOTS, "fast_steps": BUDGETS[FAST]["steps"],
        "full_steps": BUDGETS[FULL]["steps"],
        "full_tokens_total": BUDGETS[FULL]["tokens_total"], "seed": SEED,
        "suite_n": SUITE_N, "fact_floor": FACT_FLOOR, "primary_top1_min": PRIMARY_TOP1_MIN,
        "lang_ni_margin_bpb": LANG_NI_MARGIN_BPB, "attn_unused_mass": ATTN_UNUSED_MASS,
        "mem_norm_min": MEM_NORM_MIN, "holm": {"fact": HOLM_M_FACT, "lm": HOLM_M_LM,
                                               "harm": HOLM_M_HARM, "recall": HOLM_M_RECALL},
        "arms": {a: ARM_SPECS[a] for a in ARMS},
        "ruler_mode_std": RULER_MODE_STD, "ruler_plugs": {a: list(RULER_PLUGS[a]) for a in ARMS},
        "fact_modes": {a: list(FACT_MODES[a]) for a in ARMS},
    }
    chk(LAM_FACT == 0.01 and K_TOKENS == 8 and BANK_RANK == 64 and BANK_MAX_POS == 64 and
        BANK_ADDED_PARAMS == 227840 and MEM_POS_PARAMS == 3072 and ADDED_PARAMS == 230912 and
        TOTAL_PARAMS == 7017728 and DROPOUT_P == 0.5 and EARLY_GAP == 256 and MEM_CTX == 768 and
        TOKENS_PER_STEP == 4096 and BUDGETS[FAST]["steps"] == 300 and
        BUDGETS[FULL]["steps"] == 34179 and BUDGETS[FULL]["tokens_total"] == 139997184 and
        SEED == 20261225 and DATA_SEED == 20261224, "core constants mismatch")
    chk(len(ARMS) == 4 and PRIMARY == "e10b-cond-mem" and DROPOUT in ARMS and POSFIX in ARMS and
        SHUFFLED in ARMS, "arm set mismatch")

    # ---- 2) frozen + parent hashes ----
    out["frozen"] = check_frozen()
    out["parents"] = check_parents()
    chk(out["frozen"]["ok"], "frozen assets: " + "; ".join(out["frozen"]["problems"]))
    chk(out["parents"]["ok"], "parents: " + "; ".join(out["parents"]["problems"]))

    # ---- 3) plan / suites (frozen E10 assets) ----
    plan_ok = bool(PLAN_NPZ.exists() and SUITE_VAL.exists() and SUITE_TEST.exists() and
                   plan_meta is not None)
    chk(plan_ok, "missing frozen E10 plan/suites")
    if plan_ok:
        plan = e10.load_train_plan()
        suites = {s: e10.load_suite(s) for s in ("val", "test")}
        pchk = {
            "train_plan_sha256": sha_or_none(PLAN_NPZ),
            "train_plan_sha_matches_meta": bool(sha_or_none(PLAN_NPZ) == plan_meta.get("train_plan_sha256")),
            "suite_val_sha256": sha_or_none(SUITE_VAL),
            "suite_val_sha_matches_meta": bool(sha_or_none(SUITE_VAL) == plan_meta.get("suite_val_sha256")),
            "suite_test_sha256": sha_or_none(SUITE_TEST),
            "suite_test_sha_matches_meta": bool(sha_or_none(SUITE_TEST) == plan_meta.get("suite_test_sha256")),
            "steps": int(plan["steps"]),
            "suite_counts": {s: len(suites[s]) for s in suites},
            "suite_stats": {s: e10.suite_stats(suites[s]) for s in suites},
        }
        mm_tr = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        bad = 0
        rng = np.random.default_rng(7)
        samp = [0, 1, 2, 17, 299, 300, 1000, 17000, 34178] + [int(x) for x in rng.integers(0, 34179, 180)]
        for s in samp:
            ts = e10.train_tasks_for_step(plan, s)
            for slot, t in enumerate(ts):
                if not (len(set(t["cand_ids"])) == 4 and
                        t["cand_ids"][t["answer"]] in t["a_ids"] and len(t["a_ids"]) <= 60 and
                        len(t["q_ids"]) <= 32):
                    bad += 1
                off = int((plan["syn"] if slot == 0 else plan["nat"])["filler_off"][s])
                b = np.asarray(mm_tr[off:off + EARLY_GAP], dtype=np.int64)
                if any(int(c) in set(int(x) for x in b) for c in t["cand_ids"]):
                    bad += 1
        pchk["sampled_plan_violations"] = int(bad)
        pchk["plan_ok"] = bool(pchk["train_plan_sha_matches_meta"] and pchk["suite_val_sha_matches_meta"]
                               and pchk["suite_test_sha_matches_meta"]
                               and pchk["suite_counts"]["test"] == 600
                               and pchk["suite_counts"]["val"] == 300
                               and bad == 0 and
                               all(pchk["suite_stats"][s]["gap_violations"] == 0 and
                                   pchk["suite_stats"][s]["truncated_tail_candidate_hits"] == 0 and
                                   pchk["suite_stats"][s]["gold_in_filler"] == 0
                                   for s in suites))
        out["plan"] = pchk
        chk(pchk["plan_ok"], f"plan/suite audit failed: {pchk}")

    # ---- 4) leakage (E10b leakage json, identical frozen plan/suites) ----
    leak = _read_json(LEAK_PATH) if LEAK_PATH.exists() else None
    if leak is not None:
        keys = ("train_plan_streams_checked", "train_plan_streams_with_heldout_shingle",
                "train_plan_tail_candidate_hits", "train_plan_gap_violations",
                "suite_tasks_checked", "suite_streams_with_heldout_shingle",
                "suite_aq_shingles_checked", "suite_aq_train_bin_matching_shingles",
                "suite_aq_train_bin_tasks_touched",
                "suite_aq_max_task_shingle_match_fraction_in_train_bin",
                "suite_aq_tasks_half_covered_in_train_bin", "suite_aq_dev_ruler_overlapping_shingles",
                "parent_leakage_sha256", "e10_leakage_sha256", "elapsed_s")
        out["leakage"] = {k: leak.get(k) for k in keys}
        chk(leak["train_plan_streams_with_heldout_shingle"] == 0 and
            leak["train_plan_tail_candidate_hits"] == 0 and leak["train_plan_gap_violations"] == 0 and
            leak["train_plan_streams_checked"] >= 68358 and leak["suite_tasks_checked"] >= 900 and
            leak["suite_aq_tasks_half_covered_in_train_bin"] == 0 and
            leak["suite_streams_with_heldout_shingle"] > 0,
            f"leakage audit not clean: {out['leakage']}")
    else:
        out["leakage"] = None
        chk(False, "missing leakage_e10c.json (run leakage)")

    # ---- 5) analytic == built params (full) ----
    counts = {}
    models = {}
    for arm in ARMS:
        m_, b_, c_ = build_model(arm, tiny=False, seed=SEED, device=dev)
        n = int(sum(p.numel() for p in m_.parameters()) + sum(p.numel() for p in b_.parameters()))
        counts[arm] = {"built": n, "analytic": analytic_param_breakdown(arm)["total"],
                       "added": int(n - 6786816),
                       "bank": int(b_.num_params()), "mem_pos": int(m_.mem_pos.numel())}
        models[arm] = (m_, b_)
    out["params"] = counts
    chk(all(v["built"] == 7017728 and v["analytic"] == 7017728 and v["added"] == 230912 and
            v["bank"] == 227840 and v["mem_pos"] == 3072 for v in counts.values()),
        f"param counts mismatch: {counts}")
    eff = efficiency_spec()
    chk(eff["added_flops_per_nominal_token_cond"] > 0 and
        eff["added_flops_per_nominal_token_always_on"] > eff["added_flops_per_nominal_token_cond"] and
        eff["e10_param_plain_vs_e10b_delta"] == -3584 and
        m2.flops_per_token("2l-p0")["total"] == eff["base_flops_per_token_T256"],
        f"efficiency spec mismatch: {eff}")

    # ---- 6) init equality + plain-path parity with the parent skeleton ----
    ref_plain, _ = m2.build_model("2l-p0", tiny=False, seed=SEED, device=dev)
    eq_bb = all(all(torch.equal(models[a][0].state_dict()[k], models[PRIMARY][0].state_dict()[k])
                    for k in models[PRIMARY][0].state_dict() if k != "mem_pos") for a in ARMS)
    eq_mp = all(torch.equal(models[a][0].mem_pos, models[PRIMARY][0].mem_pos) for a in ARMS)
    eq_bank = all(all(torch.equal(models[a][1].state_dict()[k], models[PRIMARY][1].state_dict()[k])
                      for k in models[PRIMARY][1].state_dict()) for a in ARMS)
    eq_parent = all(torch.equal(models[PRIMARY][0].state_dict()[k], ref_plain.state_dict()[k])
                    for k in ref_plain.state_dict())
    out["init_equality"] = {"backbones_bitwise_equal": bool(eq_bb), "mem_pos_bitwise_equal": bool(eq_mp),
                            "banks_bitwise_equal": bool(eq_bank),
                            "backbone_equals_m2_2l_p0": bool(eq_parent)}
    chk(eq_bb and eq_mp and eq_bank and eq_parent, f"init equality failed: {out['init_equality']}")
    # plain forward parity: MemPosTwoLLM backbone with the same weights == m2.TwoLLM forward_chunk
    mt, bt, ct = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    plain_ref = m2.TwoLLM(ct)
    plain_ref.load_state_dict({k: v for k, v in mt.state_dict().items() if k != "mem_pos"})
    gg = torch.Generator().manual_seed(3)
    xq = torch.randint(0, VOCAB, (2, 24), generator=gg)
    with torch.no_grad():
        d_plainfwd = _logits_max_diff(mt.forward_chunk(xq, state=None)[0],
                                      plain_ref.forward_chunk(xq, state=None)[0])
    out["init_equality"]["plain_forward_parity_with_m2_TwoLLM_max_diff"] = d_plainfwd
    chk(d_plainfwd == 0.0, f"plain forward parity failed: {d_plainfwd}")
    # seed-change verification: E10b parent seed-20261224 init intact (hash-pinned); E10c code
    # at BASE_SEED reproduces it bitwise; E10c at SEED 20261225 differs and matches its pin.
    import plastic_8k_2l_e10b as e10b
    e10b_m, e10b_b, _ = e10b.build_model(PRIMARY, tiny=False, seed=BASE_SEED, device=dev)
    dig_e10b = init_digest(e10b_m, e10b_b)
    m24, b24, _ = build_model(PRIMARY, tiny=False, seed=BASE_SEED, device=dev)
    dig_c24 = init_digest(m24, b24)
    dig_c25 = init_digest(models[PRIMARY][0], models[PRIMARY][1])
    sd_c = models[PRIMARY][0].state_dict()
    sd_b = e10b_m.state_dict()
    seed_init_maxdiff = max(float((sd_c[k].detach() - sd_b[k].detach()).abs().max())
                            for k in sorted(sd_c) if k in sd_b and sd_c[k].is_floating_point())
    m2_24, _ = m2.build_model("2l-p0", tiny=False, seed=BASE_SEED, device=dev)
    dig_m2_24 = init_digest(m2_24)
    dig_m2_25 = init_digest(ref_plain)
    sv = {
        "e10b_module_seed": int(e10b.SEED), "e10b_module_data_seed": int(e10b.DATA_SEED),
        "e10c_seed": SEED, "e10c_data_seed": DATA_SEED, "parent_seed": BASE_SEED,
        "e10b_init_digest_seed_20261224": dig_e10b,
        "e10b_init_digest_pinned": E10B_INIT_DIGEST_20261224,
        "e10c_init_digest_at_base_seed_20261224": dig_c24,
        "e10c_init_digest_seed_20261225": dig_c25,
        "e10c_init_digest_pinned": E10C_INIT_DIGEST_20261225,
        "seed_20261225_vs_e10b_max_abs_weight_diff": seed_init_maxdiff,
        "state_dict_keys_identical": bool(sorted(sd_c) == sorted(sd_b)),
        "m2_plain_digest_20261224": dig_m2_24, "m2_plain_digest_20261225": dig_m2_25,
        "m2_plain_pins_ok": bool(dig_m2_24 == M2_PLAIN_INIT_DIGEST_20261224 and
                                 dig_m2_25 == M2_PLAIN_INIT_DIGEST_20261225),
    }
    out["seed_verification"] = sv
    chk(int(e10b.SEED) == BASE_SEED and int(e10b.DATA_SEED) == DATA_SEED,
        f"E10b parent module seed changed: {sv}")
    chk(dig_e10b == E10B_INIT_DIGEST_20261224, f"E10b seed-20261224 init digest mismatch: {sv}")
    chk(dig_c24 == E10B_INIT_DIGEST_20261224 and sorted(sd_c) == sorted(sd_b),
        f"E10c code at base seed does not reproduce E10b init bitwise: {sv}")
    chk(dig_c25 == E10C_INIT_DIGEST_20261225 and dig_c25 != dig_e10b and seed_init_maxdiff > 1e-4,
        f"E10c seed-20261225 init mismatch/not different: {sv}")
    chk(sv["m2_plain_pins_ok"], f"m2 plain init digest pins failed: {sv}")

    # ---- 7) position-fix interface checks ----
    win = p8.load_windows()
    boundaries = _read_json(p8.BOUNDARIES_PATH)["boundaries"]
    book_start = {int(bk["book_id"]): int(bk["tok_start"]) for bk in boundaries}
    mm_tr = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    plan = e10.load_train_plan()
    tasks0 = e10.train_tasks_for_step(plan, 0)
    m_, b_, c_ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    g = torch.Generator().manual_seed(0)
    q = torch.randint(0, VOCAB, (2, 10), generator=g)
    q[1, 6:] = 0
    ql = torch.tensor([10, 6])
    T = int(q.shape[1])
    with torch.no_grad():
        mm_ = torch.randn(2, K_TOKENS, int(c_["d_model"]), generator=g) * 0.1
        lg_mem, st_mem = forward_with_memory(m_, mm_, q, ql, want_attn=True)
        captured = {}
        hh = m_.blocks[0].register_forward_pre_hook(
            lambda mod, inp: captured.setdefault("x", inp[0].detach().clone()))
        _ = forward_with_memory(m_, mm_, q, ql)
        hh.remove()
        xin = captured["x"]
        d_mem_in = float((xin[:, :K_TOKENS] - (mm_ + m_.mem_pos.unsqueeze(0))).abs().max())
        d_q_in = float((xin[:, K_TOKENS:] - (m_.tok_emb(q) + m_.pos_emb(torch.arange(T)).unsqueeze(0))).abs().max())
        dlt = torch.randn(K_TOKENS, int(c_["d_model"]), generator=g) * 0.5
        m_pe = copy.deepcopy(m_)
        with torch.no_grad():
            m_pe.pos_emb.weight[:K_TOKENS] += dlt
        cap_pe = {}
        hpe = m_pe.blocks[0].register_forward_pre_hook(
            lambda mod, inp: cap_pe.setdefault("x", inp[0].detach().clone()))
        _ = forward_with_memory(m_pe, mm_, q, ql)
        hpe.remove()
        d_mem_pe = float((cap_pe["x"][:, :K_TOKENS] - xin[:, :K_TOKENS]).abs().max())
        d_q_pe = float((cap_pe["x"][:, K_TOKENS:] - xin[:, K_TOKENS:]).abs().max())
        m_mp = copy.deepcopy(m_)
        with torch.no_grad():
            m_mp.mem_pos += dlt
        cap_mp = {}
        hmp = m_mp.blocks[0].register_forward_pre_hook(
            lambda mod, inp: cap_mp.setdefault("x", inp[0].detach().clone()))
        _ = forward_with_memory(m_mp, mm_, q, ql)
        hmp.remove()
        d_mem_mp = float((cap_mp["x"][:, :K_TOKENS] - xin[:, :K_TOKENS]).abs().max())
        d_q_mp = float((cap_mp["x"][:, K_TOKENS:] - xin[:, K_TOKENS:]).abs().max())
        lg_mp = forward_with_memory(m_mp, mm_, q, ql)
        d_mp = _logits_max_diff(lg_mp, lg_mem)
        d_pin = _logits_max_diff(m_.forward_chunk(q, state=None)[0],
                                 m_mp.forward_chunk(q, state=None)[0])
        # manual replica
        lg_plain = m_.forward_chunk(q, state=None)[0]
        xx = m_.drop(m_.tok_emb(q) + m_.pos_emb(torch.arange(T)).unsqueeze(0))
        for blk in m_.blocks:
            xx, _p = e10.block_with_attn(blk, xx)
        lg_man = m_.head(m_.ln_f(xx))
        d_att = _logits_max_diff(lg_plain, lg_man)
        # zero qkv => memory has zero effect
        m0 = copy.deepcopy(m_)
        with torch.no_grad():
            for blk in m0.blocks:
                blk.qkv.weight.zero_()
        lg_plain0 = m0.forward_chunk(q, state=None)[0]
        lg_mem0 = forward_with_memory(m0, mm_, q, ql)
        d0 = max(_logits_max_diff(lg_mem0[0, K_TOKENS:K_TOKENS + T], lg_plain0[0]),
                 _logits_max_diff(lg_mem0[1, K_TOKENS:K_TOKENS + 6], lg_plain0[1, :6]))
        d1 = _logits_max_diff(lg_mem[0, K_TOKENS:K_TOKENS + T], lg_plain[0])
        # ctx boundary T=256
        q256 = torch.randint(0, VOCAB, (1, CTX), generator=g)
        mm256 = torch.randn(1, K_TOKENS, int(c_["d_model"]), generator=g) * 0.1
        lg256 = forward_with_memory(m_, mm256, q256, torch.tensor([CTX]))
    out["interface"] = {
        "position_mapping": {
            "memory": "x_mem[k] = mem_k + mem_pos[k] (dedicated learned embedding; never pos_emb)",
            "query": "x_q[t] = tok_emb(q_t) + pos_emb[t] (t = 0..T-1; exact plain positions)",
        },
        "blocks_input_memory_slice_max_diff": d_mem_in,
        "blocks_input_query_slice_vs_tokemb_plus_posemb_max_diff": d_q_in,
        "forward_len_T10": int(xin.shape[1]),
        "forward_len_T256": int(lg256.shape[1]),
        "pos_emb_rows_0_K_perturbation_effect_on_memory_slice": d_mem_pe,
        "pos_emb_rows_0_K_perturbation_effect_on_query_slice": d_q_pe,
        "mem_pos_perturbation_effect_on_memory_slice": d_mem_mp,
        "mem_pos_perturbation_effect_on_query_slice": d_q_mp,
        "mem_pos_perturbation_effect_on_memory_forward": d_mp,
        "mem_pos_perturbation_effect_on_plain_forward": d_pin,
        "manual_attention_vs_forward_max_diff": d_att,
        "zero_qkv_memory_effect_max_diff": d0,
        "memory_effect_at_init_max_diff": d1,
        "attn_stats_present": bool(len(st_mem) == 2 and all("last" in s for s in st_mem)),
    }
    chk(d_mem_in < 1e-6 and d_q_in < 1e-6, f"position mapping input check failed: {d_mem_in}, {d_q_in}")
    chk(int(xin.shape[1]) == K_TOKENS + T and int(lg256.shape[1]) == K_TOKENS + CTX,
        "forward length / no query token dropped check failed")
    chk(d_mem_pe == 0.0 and d_q_pe > 1e-4, f"memory tokens depend on pos_emb rows 0..K-1 ({d_mem_pe}, {d_q_pe})")
    chk(d_mem_mp > 1e-4 and d_q_mp == 0.0, f"query slice depends on mem_pos ({d_mem_mp}, {d_q_mp})")
    chk(d_mp > 1e-4, f"mem_pos perturbation does not change memory forward ({d_mp})")
    chk(d_pin == 0.0, f"plain path depends on mem_pos ({d_pin})")
    chk(d_att < 1e-4, f"manual attention replica mismatch {d_att}")
    chk(d0 < 1e-6, f"memory interface not purely attention-mediated (zero-qkv diff {d0})")
    chk(d1 > 1e-7, f"memory tokens have no effect at init ({d1})")

    # ---- 8) conditional routing / dropout / gradients / objective / trajectory ----
    # 8a) cond plain-path parity with e10's plain step (bitwise CE_ntp)
    mc_, bc_, cc_ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    plain_ref2 = m2.TwoLLM(cc_)
    plain_ref2.load_state_dict({k: v for k, v in mc_.state_dict().items() if k != "mem_pos"})
    w0 = win["steps_data"][0]
    with torch.no_grad():
        _, i_ours = e10c_step_loss(mc_, bc_, mm_tr, w0, book_start, tasks0, dev, PRIMARY,
                                   lam_fact=0.0, want_diag=False)
        l_e10, i_e10 = e10.e10_step_loss(plain_ref2, None, mm_tr, w0, book_start, tasks0, dev,
                                         "plain", lam_fact=0.0, lam_ntp=1.0, want_diag=False)
    d_ce_ntp = abs(float(i_ours["ce_ntp"]) - float(i_e10["ce_ntp"]))
    out["cond_plain_path_parity"] = {
        "e10b_cond_ce_ntp": float(i_ours["ce_ntp"]), "e10_plain_ce_ntp": float(i_e10["ce_ntp"]),
        "abs_diff": d_ce_ntp, "ntp_memory_applied": i_ours.get("ntp_memory_applied"),
        "mem_ntp_norm": i_ours.get("mem_ntp_norm")}
    chk(d_ce_ntp < 1e-6 and i_ours.get("ntp_memory_applied") == 0 and
        i_ours.get("mem_ntp_norm") == 0.0,
        f"cond arm NTP plain-path parity failed: {out['cond_plain_path_parity']}")

    # 8b) gradient separation on the cond arm
    mc2, bc2, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    mc2.zero_grad(set_to_none=True); bc2.zero_grad(set_to_none=True)
    loss_ntp, _i = e10c_step_loss(mc2, bc2, mm_tr, w0, book_start, tasks0, dev, PRIMARY, lam_fact=0.0)
    loss_ntp.backward()
    gb_ntp = [0.0 if p.grad is None else float(p.grad.abs().max()) for p in bc2.parameters()]
    gmp_ntp = 0.0 if mc2.mem_pos.grad is None else float(mc2.mem_pos.grad.abs().max())
    gbb_ntp = [0.0 if p.grad is None else float(p.grad.abs().max())
               for n_, p in mc2.named_parameters() if n_ != "mem_pos"]
    out["gradient_path"] = {
        "cond_ntp_only_bank_grads": gb_ntp, "cond_ntp_only_mem_pos_grad": gmp_ntp,
        "cond_ntp_only_backbone_params_with_grad": int(sum(1 for x in gbb_ntp if x > 0)),
        "cond_ntp_only_backbone_params_total": len(gbb_ntp),
    }
    chk(max(gb_ntp) == 0.0 and gmp_ntp == 0.0, "cond CE_ntp-only step sent gradient to writer/mem_pos")
    chk(all(x > 0 for x in gbb_ntp), "cond CE_ntp-only step missing plain-backbone gradient")
    Aemb, M = _a_embeddings(mc2, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
    mem_chk = write_memory(mc2, bc2, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
    g_tok = torch.autograd.grad(mem_chk.sum(), mc2.tok_emb.weight, allow_unused=True)[0]
    mc2.zero_grad(set_to_none=True); bc2.zero_grad(set_to_none=True)
    loss_f, info_f = e10c_step_loss(mc2, bc2, mm_tr, w0, book_start, tasks0, dev, PRIMARY,
                                    lam_fact=1.0, lam_ntp=0.0, want_diag=True)
    loss_f.backward()
    g_bank_f = [0.0 if p.grad is None else float(p.grad.abs().max()) for p in bc2.parameters()]
    g_mempos_f = 0.0 if mc2.mem_pos.grad is None else float(mc2.mem_pos.grad.abs().max())
    g_model_f = [0.0 if p.grad is None else float(p.grad.abs().max())
                 for n_, p in mc2.named_parameters() if n_ != "mem_pos"]
    a_only = [t for t in tasks0[0]["a_ids"]
              if t not in set(tasks0[0]["q_ids"]) and t not in set(tasks0[0]["cand_ids"])]
    row_grads = [float(mc2.tok_emb.weight.grad[t].abs().max()) for t in a_only] if a_only else []
    out["gradient_path"].update({
        "writer_input_detached": bool(not Aemb.requires_grad),
        "write_path_grad_to_tok_emb": None if g_tok is None else float(g_tok.abs().max()),
        "bank_grad_max_ce_fact_only": g_bank_f,
        "mem_pos_grad_ce_fact_only": g_mempos_f,
        "n_model_params_with_grad_ce_fact_only": len(g_model_f),
        "model_min_grad_max_ce_fact_only": min(g_model_f),
        "early_segment_only_tokens": len(a_only),
        "early_segment_only_max_row_grad": (max(row_grads) if row_grads else None),
        "ce_fact_diag": {k: info_f.get(k) for k in ("mem_norm", "mem_task_diff", "mem_ntp_norm",
                                                    "attn_mass_mem_last_L0", "attn_mass_mem_last_L1")}})
    chk(not Aemb.requires_grad and g_tok is None, "write path not isolated from tok_emb")
    chk(all(x > 0 for x in g_bank_f) and len(g_bank_f) == 7 and g_mempos_f > 0,
        f"writer/mem_pos missing CE_fact gradient: {g_bank_f}, mem_pos {g_mempos_f}")
    chk(all(x > 0 for x in g_model_f), "backbone CE_fact gradient missing")
    chk(len(a_only) > 0 and max(row_grads) == 0.0, "early-segment-only token rows received gradient")

    # 8c) objective linearity (cond + always-on)
    lin = {}
    for arm in (PRIMARY, POSFIX):
        lin[arm] = {}
        for lam in (0.0, 0.01, 0.1, 1.0):
            m2_, b2_, _ = build_model(arm, tiny=True, seed=SEED, device=dev)
            loss, info = e10c_step_loss(m2_, b2_, mm_tr, w0, book_start, tasks0, dev, arm,
                                        lam_fact=lam)
            lin[arm][str(lam)] = abs(float(loss.detach()) - info["ce_ntp"] - lam * info["ce_fact"])
    out["objective"]["lam_linearity_residuals"] = lin
    chk(all(v < 1e-4 for arm in lin for v in lin[arm].values()), f"objective not linear in lam_fact: {lin}")

    # 8d) dropout audit
    ms_a = ntp_dropout_mask(7)
    ms_b = ntp_dropout_mask(7)
    rate300 = float(np.mean([ntp_dropout_mask(s).mean() for s in range(300)]))
    s_none = next((s for s in range(200) if not ntp_dropout_mask(s).any()), None)
    s_some = next((s for s in range(200) if ntp_dropout_mask(s).any()), None)
    md_, bd_, _ = build_model(DROPOUT, tiny=True, seed=SEED, device=dev)
    mp_, bp_, _ = build_model(POSFIX, tiny=True, seed=SEED, device=dev)
    with torch.no_grad():
        _, i_d0 = e10c_step_loss(md_, bd_, mm_tr, w0, book_start, tasks0, dev, DROPOUT, step=int(s_none))
        _, i_p0 = e10c_step_loss(mp_, bp_, mm_tr, w0, book_start, tasks0, dev, POSFIX, step=0)
        _, i_d1 = e10c_step_loss(md_, bd_, mm_tr, w0, book_start, tasks0, dev, DROPOUT, step=int(s_some))
    out["dropout"] = {
        "p": DROPOUT_P, "rng": DROPOUT_RNG_SCHEME,
        "mask_deterministic": bool(np.array_equal(ms_a, ms_b)),
        "mask_step7": ms_a.tolist(),
        "mean_null_frac_steps_0_299": round(rate300, 4),
        "step_all_keep": int(s_none), "step_some_drop": int(s_some),
        "ce_ntp_all_keep_vs_posfix": [float(i_d0["ce_ntp"]), float(i_p0["ce_ntp"])],
        "ce_ntp_some_drop": float(i_d1["ce_ntp"]),
        "drop_frac_some_drop": i_d1.get("ntp_drop_frac"),
        "null_memory_is_zeros": True,
    }
    chk(bool(np.array_equal(ms_a, ms_b)) and abs(rate300 - 0.5) <= 0.07,
        f"dropout mask determinism/rate failed: {out['dropout']}")
    chk(abs(i_d0["ce_ntp"] - i_p0["ce_ntp"]) < 1e-6 and abs(i_d1["ce_ntp"] - i_p0["ce_ntp"]) > 1e-6,
        f"dropout all-keep/some-drop behaviour failed: {out['dropout']}")

    # 8e) shuffled conditional convention + tiny trajectory for all 4 arms
    msh, bsh, _ = build_model(SHUFFLED, tiny=True, seed=SEED, device=dev)
    with torch.no_grad():
        mem_own = write_memory(msh, bsh, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
        mem_sw = write_memory(msh, bsh, [tasks0[1]["a_ids"], tasks0[0]["a_ids"]])
    _, info_sh = e10c_step_loss(msh, bsh, mm_tr, w0, book_start, tasks0, dev, SHUFFLED,
                                want_diag=True)
    out["shuffled_convention"] = {
        "mem_own_vs_swapped_max_diff": float((mem_own - mem_sw).abs().max()),
        "mem_task_diff_shuffled_step": info_sh.get("mem_task_diff")}
    chk(float((mem_own - mem_sw).abs().max()) > 1e-6, "shuffled conditional memory source identical to own source")

    def _two(arm):
        mm2, bb2, cc2 = build_model(arm, tiny=True, seed=SEED, device=dev)
        ps = list(mm2.parameters()) + list(bb2.parameters())
        opt = torch.optim.AdamW(ps, lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
        losses = []
        for s in (0, 1):
            opt.zero_grad(set_to_none=True)
            ts = e10.train_tasks_for_step(plan, s)
            loss, _ = e10c_step_loss(mm2, bb2, mm_tr, win["steps_data"][s], book_start, ts, dev,
                                     arm, step=s)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, p8.GRAD_CLIP)
            opt.step()
            losses.append(float(loss.detach()))
        return mm2, bb2, losses

    traj = {arm: _two(arm) for arm in ARMS}
    div_ps = max(float((a.detach() - bq.detach()).abs().max())
                 for a, bq in zip(traj[PRIMARY][1].parameters(), traj[SHUFFLED][1].parameters()))
    div_pf = max(float((a.detach() - bq.detach()).abs().max())
                 for a, bq in zip(traj[PRIMARY][0].parameters(), traj[POSFIX][0].parameters()))
    div_dp = max(float((a.detach() - bq.detach()).abs().max())
                 for a, bq in zip(traj[DROPOUT][0].parameters(), traj[POSFIX][0].parameters()))
    out["trajectory"] = {"losses": {arm: traj[arm][2] for arm in ARMS},
                         "bank_max_diff_cond_vs_shuffled": div_ps,
                         "model_max_diff_cond_vs_posfix": div_pf,
                         "model_max_diff_dropout_vs_posfix": div_dp}
    chk(all(math.isfinite(v) for arm in ARMS for v in traj[arm][2]), f"non-finite tiny losses: {out['trajectory']}")
    chk(div_ps > 1e-6 and div_pf > 1e-6 and div_dp > 1e-6,
        f"arms did not diverge after 2 steps: {out['trajectory']}")

    # ---- 9) ruler scorer parity + mode mapping ----
    tasks_dev, meta_dev, by_fam, tsha = p8.load_dev_tasks()
    t_c = by_fam["cloze_open"][0]
    sc_plain = p8.StreamScorer(m_, dev, plug=None, use_amp=False)
    sc_plain_b = E10cRulerScorer(m_, None, dev, mode="plain", use_amp=False)
    pos = [len(t_c["prompt_ids"]) - 1]
    d_sc = float(np.abs(sc_plain.logprobs_at(t_c["prompt_ids"], pos)[0] -
                        sc_plain_b.logprobs_at(t_c["prompt_ids"], pos)[0]).max())
    seq = [((i * 37) % (VOCAB - 1)) + 1 for i in range(300)]
    sc_mem = E10cRulerScorer(m_, b_, dev, mode="mem", use_amp=False)
    p0m = sc_mem.logprobs_at(seq[:200], [10])[0]
    p0p = sc_plain.logprobs_at(seq[:200], [10])[0]
    p1m = sc_mem.logprobs_at(seq, [280])[0]
    p1p = sc_plain.logprobs_at(seq, [280])[0]
    sc_sh = E10cRulerScorer(m_, b_, dev, mode="shuffled", use_amp=False)
    p1_sh = sc_sh.logprobs_at(seq, [280], shuffle_ids=seq)[0]
    mm_map = {arm: {"standard": ruler_mode_for(arm, None),
                    "plugs": {pl: ruler_mode_for(arm, pl) for pl in RULER_PLUGS[arm]}} for arm in ARMS}
    out["ruler_scorer"] = {
        "plain_parity_max_diff": d_sc,
        "first_chunk_plain_max_diff": float(np.abs(p0m - p0p).max()),
        "later_chunk_memory_effect_max_diff": float(np.abs(p1m - p1p).max()),
        "shuffled_same_source_max_diff": float(np.abs(p1m - p1_sh).max()),
        "mode_mapping": mm_map}
    chk(d_sc < 1e-5 and float(np.abs(p0m - p0p).max()) < 1e-5 and
        float(np.abs(p1m - p1p).max()) > 1e-6 and float(np.abs(p1m - p1_sh).max()) < 1e-6,
        f"ruler scorer convention failed: {out['ruler_scorer']}")
    chk(mm_map[PRIMARY]["standard"] == "plain" and mm_map[SHUFFLED]["standard"] == "plain" and
        mm_map[DROPOUT]["standard"] == "mem" and mm_map[POSFIX]["standard"] == "mem" and
        mm_map[PRIMARY]["plugs"]["memoff"] == "plain" and
        mm_map[PRIMARY]["plugs"]["forced_mem"] == "mem" and
        all(mm_map[a]["plugs"]["memoff"] == "plain" for a in ARMS), f"mode mapping failed: {mm_map}")
    out["ruler_tasks"] = {"tasks_sha256": tsha, "n_tasks": len(tasks_dev),
                          "n_lm_blocks": len(by_fam["lm_block"]),
                          "lm_block_len": len(by_fam["lm_block"][0]["ids"])}
    chk(tsha == FROZEN_V1_TASKS_SHA and len(tasks_dev) == 696 and len(by_fam["lm_block"]) == 29,
        "frozen 8k ruler task counts / sha mismatch")

    # ---- 10) E10 read-only refs: hashes, values, per_book integrity ----
    d10 = _e10_full()
    refs = {"full_results_sha256": sha_or_none(E10_FULL_RESULTS),
            "e10_plain_lm_block_bpb": d10["arms"][E10_PLAIN_REF]["summaries"]["lm_block"]["bpb"],
            "e10_param_plain_lm_block_bpb": d10["arms"][E10_PARAM_PLAIN_REF]["summaries"]["lm_block"]["bpb"],
            "e10_plain_cloze_mc": d10["arms"][E10_PLAIN_REF]["summaries"]["cloze_mc"]["acc"],
            "e10_plain_recall_near": d10["arms"][E10_PLAIN_REF]["summaries"]["recall_near"]["acc"],
            "fact_refs": {}}
    for (ra, rm), key in E10_FACT_REF_KEY.items():
        pb = _e10_ref_fact_per_book(ra, rm)
        n = sum(v["n"] for v in pb.values())
        k = sum(v["k"] for v in pb.values())
        top = d10["fact_family"]["comparisons"][key]["top1"]
        refs["fact_refs"][f"{ra}[{rm}]"] = {"n": n, "b_k": k, "acc": round(k / n, 4),
                                            "e10_reported_b_k": top["b_k"],
                                            "e10_reported_b_acc": top["b_acc"]}
        chk(n == 600 and k == int(top["b_k"]) and
            abs(k / n - float(top["b_acc"])) < 1e-3,
            f"E10 ref per_book integrity failed for {ra}[{rm}]: n={n} k={k} vs {top['b_k']}/{top['b_acc']}")
    for ra, key in E10_RECALL_REF_KEY.items():
        pb = _e10_ref_recall_per_book(ra)
        n = sum(v["n"] for v in pb.values())
        k = sum(v["k"] for v in pb.values())
        top = d10["recall_family_secondary"]["comparisons"][key]["top1"]
        refs["fact_refs"][f"recall_{ra}"] = {"n": n, "b_k": k, "acc": round(k / n, 4),
                                             "e10_reported_b_k": top["b_k"]}
        chk(n == 232 and k == int(top["b_k"]), f"E10 recall ref per_book integrity failed for {ra}")
    out["e10_refs"] = refs
    chk(abs(refs["e10_plain_lm_block_bpb"] - E10_PLAIN_FULL_BPB) < 1e-5 and
        abs(refs["e10_param_plain_lm_block_bpb"] - E10_PARAM_PLAIN_FULL_BPB) < 1e-5 and
        abs(refs["e10_plain_cloze_mc"] - 0.6724) < 1e-4 and
        abs(refs["e10_plain_recall_near"] - 0.1724) < 1e-4,
        f"E10 read-only ref values mismatch: {refs}")
    if E8_FULL_RESULTS.exists():
        out["e10_refs"]["e8_plain_full_bpb"] = _e8_recall_far_acc() and E8_PLAIN_FULL_BPB
        chk(abs(E8_PLAIN_FULL_BPB - 1.56955) < 1e-6, "E8 plain ref constant mismatch")

    # ---- 11) own files sha ----
    own = {}
    for relp in (MODULE, str(CONFIG_MIRROR.relative_to(ROOT)), "tests/test_plastic_8k_2l_e10c.py",
                 PROTOCOL, "local_plastic_8k_2l_e10c_run.sh", "rental_e10c_run.sh",
                 "build_e10c_rental_bundle.sh"):
        own[relp] = sha_or_none(ROOT / relp)
    out["own_files_sha256"] = own
    out["problems"] = problems
    out["all_ok"] = len(problems) == 0
    out["elapsed_s"] = round(time.time() - t0, 1)
    ART.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[e10c-audit] all_ok={out['all_ok']} problems={problems[:3]} ({out['elapsed_s']}s)",
          flush=True)
    return out


# ===================================================================== snapshot / smoke / layout
def snapshot_full_cmd(args=None):
    FULL_SNAP_DIR.mkdir(parents=True, exist_ok=True)
    man_path = FULL_SNAP_DIR / "snapshot_manifest.json"
    if man_path.exists() and not getattr(args, "force", False):
        print(f"[e10c-snapshot] exists, skipping {man_path}", flush=True)
        return _read_json(man_path)
    for src, dst in ((ROOT / MODULE, FULL_SNAP_DIR / f"code_snapshot_{MODULE}"),
                     (ROOT / PROTOCOL, FULL_SNAP_DIR / f"code_snapshot_{PROTOCOL}"),
                     (CONFIG_MIRROR, FULL_SNAP_DIR / "code_snapshot_configs_plastic_8k_2l_e10c.json")):
        if src.exists():
            dst.write_bytes(src.read_bytes())
    man = {
        "schema": "plastic_8k_2l_e10c_full_snapshot_v1", "created_utc": now_utc(), "card_e10c": CARD,
        "label": EVIDENCE_LABEL[FULL], "budget": budget_spec(FULL), "objective": OBJECTIVE_SPEC,
        "interface_spec": interface_spec(), "efficiency_spec": efficiency_spec(),
        "arms": {a: ARM_SPECS[a] for a in ARMS},
        "module_sha256": sha_or_none(ROOT / MODULE),
        "protocol_sha256": sha_or_none(ROOT / PROTOCOL),
        "config_sha256": sha_or_none(CONFIG_MIRROR),
        "plan_npz_sha256": sha_or_none(PLAN_NPZ), "suite_val_sha256": sha_or_none(SUITE_VAL),
        "suite_test_sha256": sha_or_none(SUITE_TEST),
        "e10_full_results_sha256": sha_or_none(E10_FULL_RESULTS),
        "e10b_full_results_sha256": sha_or_none(E10B_FULL_RESULTS),
        "e10b_fast_results_sha256": sha_or_none(E10B_FAST_RESULTS),
        "replication_seed": SEED, "parent_seed": BASE_SEED,
        "parents_ok": check_parents()["ok"], "frozen_ok": check_frozen()["ok"],
        "note": ("isolated full-budget snapshot written BEFORE any full-budget training; full "
                 "training refuses to start unless this manifest exists and the module sha and "
                 "budget constants match; full runs only on the operator's rented GPU."),
    }
    man_path.write_text(json.dumps(_jsonable(man), indent=1), encoding="utf-8")
    print(f"[e10c-snapshot] wrote {man_path}", flush=True)
    return man


def check_full_snapshot():
    man_path = FULL_SNAP_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError(f"missing full snapshot manifest {man_path}; run "
                           f"`plastic_8k_2l_e10c.py snapshot-full` before full training")
    man = _read_json(man_path)
    cur = sha_or_none(ROOT / MODULE)
    if man.get("module_sha256") != cur:
        raise RuntimeError(f"module sha changed since snapshot ({man.get('module_sha256')} != {cur})")
    if int(man["budget"]["steps"]) != BUDGETS[FULL]["steps"] or \
            int(man["budget"]["tokens_total"]) != BUDGETS[FULL]["tokens_total"]:
        raise RuntimeError("full budget constants differ from snapshot manifest")
    for key, path in (("plan_npz_sha256", PLAN_NPZ), ("suite_val_sha256", SUITE_VAL),
                      ("suite_test_sha256", SUITE_TEST),
                      ("e10_full_results_sha256", E10_FULL_RESULTS),
                      ("e10b_full_results_sha256", E10B_FULL_RESULTS),
                      ("e10b_fast_results_sha256", E10B_FAST_RESULTS)):
        if man.get(key) and sha_or_none(path) != man.get(key):
            raise RuntimeError(f"{key} changed since snapshot")
    if int(man.get("replication_seed", -1)) != SEED or int(man.get("parent_seed", -1)) != BASE_SEED:
        raise RuntimeError("seed constants differ from snapshot manifest")
    return man


def smoke_cmd(args=None):
    dev = p8.device_of(getattr(args, "device", None))
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    win_data = p8.load_windows()
    plan = e10.load_train_plan()
    boundaries = _read_json(p8.BOUNDARIES_PATH)["boundaries"]
    book_start = {int(b["book_id"]): int(b["tok_start"]) for b in boundaries}
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    rows = {}
    for arm in ARMS:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model, bank, cfg = build_model(arm, tiny=False, seed=SEED, device=dev)
        model.train()
        bank.train()
        ps = list(model.parameters()) + list(bank.parameters())
        opt = torch.optim.AdamW(ps, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)
        times, losses = [], []
        for s in range(4):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            ts = e10.train_tasks_for_step(plan, s)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                enabled=dev.type == "cuda"):
                loss, info = e10c_step_loss(model, bank, mm, win_data["steps_data"][s], book_start,
                                            ts, dev, arm, step=s)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, p8.GRAD_CLIP)
            opt.step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times.append(round(time.time() - t0, 4))
            losses.append(round(float(loss), 5))
        steady = float(np.mean(times[1:]))
        peak = (int(torch.cuda.max_memory_allocated()) / 1048576.0) if dev.type == "cuda" else None
        rec = {"schema": "plastic_8k_2l_e10c_smoke_v1", "created_utc": now_utc(), "card_e10c": CARD,
               "arm": arm, "device": str(dev), "step_times_s": times,
               "steady_step_s": round(steady, 4),
               "tokens_per_s": round(TOKENS_PER_STEP / max(steady, 1e-9), 1),
               "losses": losses, "peak_vram_mb": None if peak is None else round(peak, 1),
               "full_train_est_hours": round(steady * BUDGETS[FULL]["steps"] / 3600.0, 2),
               "n_params": int(sum(p.numel() for p in ps))}
        (SMOKE_DIR / f"smoke_{arm}.json").write_text(json.dumps(_jsonable(rec), indent=1),
                                                     encoding="utf-8")
        rows[arm] = rec
        print(f"[e10c-smoke] {arm} steady={rec['steady_step_s']}s/tok_s={rec['tokens_per_s']} "
              f"peak_vram_mb={rec['peak_vram_mb']} est_full_h={rec['full_train_est_hours']} "
              f"losses={losses}", flush=True)
        del model, bank, opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def layout_table():
    print(f"E10c independent-seed replication (seed {SEED}) of E10b 2L/8k selective "
          f"position-safe attention-read memory-token interface (card {CARD}) — analytic accounting")
    print(f"{'arm':<24}{'kind':<10}{'mode':<10}{'NTPmem':<8}{'params':>10}{'added':>9}{'flops/tok':>12}")
    for arm in ARMS:
        b = analytic_param_breakdown(arm)
        f = flops_per_token(arm)
        print(f"{arm:<24}{ARM_SPECS[arm]['kind']:<10}{ARM_SPECS[arm]['mode']:<10}"
              f"{str(ARM_SPECS[arm]['ntp_memory']):<8}{b['total']:>10,}{b['added_vs_plain']:>9,}"
              f"{f['total']:>12,}")
    eff = efficiency_spec()
    print("efficiency:", json.dumps(eff, indent=1))


def dump_config_cmd(args=None):
    plan_meta = _read_json(PLAN_META) if PLAN_META.exists() else {}
    cfg = {
        "schema": "plastic_8k_2l_e10c_config_v1", "card_e10c": CARD,
        "parent_e10b_card": PARENT_E10B_CARD,
        "parent_e10_card": PARENT_E10_CARD, "parent_e8_card": PARENT_E8_CARD,
        "parent_e8b_card": PARENT_E8B_CARD, "parent_2l_card": PARENT_2L_CARD,
        "protocol": PROTOCOL, "module": MODULE,
        "status": "PRE_REGISTERED_BEFORE_ANY_RUN",
        "question": ("E10c: independent-seed replication (seed 20261225) of the E10b "
                     "SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE pilot (seed 20261224): same 4 arms, "
                     "architecture, objective, data order rules, 140M-token budget, frozen "
                     "suites/plan/ruler and pre-registered endpoints; does e10b-cond-mem again "
                     "clear all early-fact controls with >= 90% pooled test top-1 AND show clean "
                     "standard plain-path language health (lm_block BPB NI +0.02 vs read-only E10 "
                     "refs, no cloze_open/cloze_mc/recall_near harm, retention healthy, @memoff "
                     "parity) with forced-memory stress reported honestly?"),
        "replication": {
            "replication_seed": SEED, "parent_seed": BASE_SEED,
            "parent_card": PARENT_E10B_CARD, "parent_reading": E10B_READING,
            "parent_commit": "4d55f31",
            "only_changes": ("SEED 20261224 -> 20261225 (model initialization via p8.seed_all; "
                             "e10b-dropout mask RNG numpy default_rng([SEED, step])); DATA_SEED "
                             "stays 20261224; frozen windows/plan/suites/ruler unchanged"),
            "seed_verification": {
                "e10b_init_digest_20261224": E10B_INIT_DIGEST_20261224,
                "e10c_init_digest_20261225": E10C_INIT_DIGEST_20261225,
                "e10c_at_20261224_equals_e10b": True,
                "m2_plain_digest_20261224": M2_PLAIN_INIT_DIGEST_20261224,
                "m2_plain_digest_20261225": M2_PLAIN_INIT_DIGEST_20261225,
            },
            "readings": {"success": READ_REPLICATED, "failed_fact": READ_FAILED_FACT,
                         "failed_language_harm": READ_FAILED_LANG,
                         "failed_uncleared": READ_FAILED_UNCLEARED,
                         "audit_suffix": "_AUDIT_NOT_OK"},
            "e10b_side_by_side": "descriptive only; NOT a verdict input",
        },
        "objective": OBJECTIVE_SPEC, "interface_spec": interface_spec(),
        "efficiency_spec": efficiency_spec(),
        "arms": {a: {"spec": ARM_SPECS[a], "param_breakdown": analytic_param_breakdown(a),
                     "flops_per_token": flops_per_token(a),
                     "ruler_standard_mode": RULER_MODE_STD[a],
                     "ruler_plugs": list(RULER_PLUGS[a]),
                     "fact_modes": list(FACT_MODES[a])} for a in ARMS},
        "budgets": {b: budget_spec(b) for b in (FAST, FULL)},
        "endpoints": {
            "primary_family": {"name": "early-fact test suite pooled top-1", "n": SUITE_N["test"],
                               "holm_m": HOLM_M_FACT, "floor": FACT_FLOOR,
                               "primary_top1_min": PRIMARY_TOP1_MIN,
                               "comparisons": [[a, ma, b, mb, label, kind]
                                               for a, ma, b, mb, label, kind in FACT_COMPARISONS]},
            "language_health": {"name": "lm_block BPB NI +0.02 vs read-only E10 refs",
                                "holm_m": HOLM_M_LM, "ni_margin_bpb": LANG_NI_MARGIN_BPB,
                                "comparisons": [[a, b, label] for a, b, label in LM_COMPARISONS],
                                "within_bundle_paired": [[a, b, label]
                                                         for a, b, label in WITHIN_LM_CONTRASTS]},
            "no_harm_families": list(NO_HARM_FAMILIES), "no_harm_comparator": E10_PLAIN_REF,
            "no_harm_holm_m": HOLM_M_HARM,
            "forced_memory_stress": {"arm": PRIMARY, "plug": "forced_mem",
                                     "holm_m": HOLM_M_STRESS, "descriptive": True},
            "recall_far_secondary": {"holm_m": HOLM_M_RECALL, "floor": 0.05,
                                     "comparisons": [[a, b, label]
                                                     for a, b, label in RECALL_COMPARISONS]},
            "diagnostics": {"attn_unused_mass": ATTN_UNUSED_MASS, "mem_norm_min": MEM_NORM_MIN,
                            "lang_recovery_bpb_max": LANG_RECOVERY_BPB_MAX},
        },
        "earlyfact_taskbed": {
            "frozen_assets_from": "runs/plastic_8k_2l_e10/ (identical E10 plan/suites)",
            "suite_n": SUITE_N, "early_gap_tokens": EARLY_GAP, "cluster_span": CLUSTER_SPAN,
            "train_plan_sha256": plan_meta.get("train_plan_sha256"),
            "suite_val_sha256": plan_meta.get("suite_val_sha256"),
            "suite_test_sha256": plan_meta.get("suite_test_sha256"),
        },
        "parent_sha256": PARENT_SHA256, "frozen_sha256": FROZEN_SHA256,
        "readonly_e10_refs": {
            "e10_full_results": _rel(E10_FULL_RESULTS), "e10_full_results_sha256": sha_or_none(E10_FULL_RESULTS),
            "e10_plain_lm_block_bpb_full": E10_PLAIN_FULL_BPB,
            "e10_param_plain_lm_block_bpb_full": E10_PARAM_PLAIN_FULL_BPB,
            "e10_plain_lm_block_bpb_fast": E10_FAST_PLAIN_BPB,
            "e8_plain_full_bpb": E8_PLAIN_FULL_BPB, "e8_plain_fast_bpb": E8_PLAIN_FAST_BPB,
            "plain_path_identity": ("the E10c plain NTP path is code-identical to E10's plain "
                                    "arm path and to E10b's plain path (same frozen "
                                    "windows/objective/data order; audited: E10c cond CE_ntp == "
                                    "e10.e10_step_loss kind='plain' CE_ntp bitwise on the same "
                                    "weights; plain forward parity with m2.TwoLLM); init seed "
                                    "differs by design (replication at 20261225); at full the E10 "
                                    "ref artifacts expose per-book aggregates only -> cluster "
                                    "bootstrap CI + exact Fisher; at fast E10 per-task rows "
                                    "exist -> paired McNemar + cluster/task CIs"),
        },
        "readonly_e10b_refs": {
            "e10b_full_results": _rel(E10B_FULL_RESULTS),
            "e10b_full_results_sha256": sha_or_none(E10B_FULL_RESULTS),
            "e10b_fast_results": _rel(E10B_FAST_RESULTS),
            "e10b_fast_results_sha256": sha_or_none(E10B_FAST_RESULTS),
            "e10b_reading": E10B_READING,
            "e10b_primary_test_top1_reported": E10B_PRIMARY_TEST_TOP1,
            "e10b_primary_lm_block_bpb": E10B_PRIMARY_LM_BLOCK_BPB,
            "note": "read-only replication parent; E10b seed-20261224 artifacts hash-pinned",
        },
        "fast_gate": ["i_all_completed_finite_loss_decreased", "ii_mechanism_engaged",
                      "iii_objective_language_sanity", "iv_audit_ok"],
        "fast_gate_note": ("E8/E10-convention criteria; draft train-batch ce_fact learnability "
                           "recorded as an informational diagnostic only"),
        "ready": bool(plan_meta.get("train_plan_sha256")),
    }
    CONFIG_MIRROR.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_MIRROR.write_text(json.dumps(_jsonable(cfg), indent=1), encoding="utf-8")
    print(f"[e10c-config] wrote {CONFIG_MIRROR}", flush=True)
    return cfg


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("layout", help="analytic param/FLOP table")
    sub.add_parser("sanity", help="tiny CPU sanity checks")
    sub.add_parser("leakage", help="16-token shingle leakage audit of the frozen E10 streams")
    sub.add_parser("audit", help="pre-registered audit")
    sub.add_parser("snapshot-full", help="isolated full-budget snapshot")
    p = sub.add_parser("smoke", help="4-step GPU smoke")
    p.add_argument("--device", default=None)
    p = sub.add_parser("train", help="train an arm")
    p.add_argument("--arm", required=True, choices=list(ARMS))
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=[FAST, FULL])
    p.add_argument("--device", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-seconds", dest="max_seconds", type=float, default=0.0)
    p.add_argument("--max-steps", dest="max_steps", type=int, default=0)
    p.add_argument("--log-every", dest="log_every", type=int, default=None)
    p.add_argument("--val-every", dest="val_every", type=int, default=None)
    p.add_argument("--out-dir", dest="out_dir", default=None)
    p.add_argument("--tiny", action="store_true")
    p = sub.add_parser("val", help="trunk-only val NLL (+ with-memory diagnostic)")
    p.add_argument("--arm", required=True, choices=list(ARMS))
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=[FAST, FULL])
    p.add_argument("--device", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("eval", help="frozen 8k dev ruler v1 eval")
    p.add_argument("--arm", required=True, choices=list(ARMS))
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=[FAST, FULL])
    p.add_argument("--plug", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("eval-fact", help="frozen early-fact suite eval")
    p.add_argument("--arm", required=True, choices=list(ARMS))
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=[FAST, FULL])
    p.add_argument("--mode", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("summarize", help="paired stats + reading -> results json/md")
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=[FAST, FULL])
    sub.add_parser("dump-config", help="write configs/plastic_8k_2l_e10c.json")

    args = ap.parse_args()
    if args.cmd == "layout":
        layout_table()
    elif args.cmd == "sanity":
        sanity_cmd(args)
    elif args.cmd == "leakage":
        leakage_cmd(args)
    elif args.cmd == "audit":
        audit_cmd(args)
    elif args.cmd == "snapshot-full":
        snapshot_full_cmd(args)
    elif args.cmd == "smoke":
        smoke_cmd(args)
    elif args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "val":
        val_cmd(args)
    elif args.cmd == "eval":
        eval_cmd(args)
    elif args.cmd == "eval-fact":
        fact_eval_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)
    elif args.cmd == "dump-config":
        dump_config_cmd(args)
    else:
        raise ValueError(args.cmd)


if __name__ == "__main__":
    main()

