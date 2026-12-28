"""plastic_8k_2l_e12.py — E12: MULTI-FACT BINDING/CAPACITY REPAIR for the selective,
position-safe attention-read memory-token interface on 2L/8k language (card t_6924547d).

Parent (READ-ONLY, hash-pinned): E11 card t_16d3eebf (commit 97fe537 module / 53299bc full
results): MEMTOKEN_MULTIFACT_FAILED at seed 20261226 (3 arms x 140M local): the selective
query-gated interface generalizes perfectly on single-fact axes (anchor 99.83%, held-out
templates 100%, gaps 100/99.2/96.7/86.7/72.5%, natural prose query 100%, language health
clean) but FAILS multi-fact and distractor interference: axis2 K=1 100% -> K=2 47% -> K=4
25% -> K=8 22% (collision rate 0.465/0.75/0.78; 87.7-100% of errors are another fact's
value); axis3_distract same-entity 44.0% / same-object 42.5% (collision 0.535/0.52). The
single pooled writer superposes all facts into the same K=8 memory vectors.

E12 tests a better multi-fact memory interface on the SAME 2L/8k skeleton and the SAME
frozen E11 evaluation suites (read-only):
  e12-slot-mem          PRIMARY slot-resolved writer: multi-fact writer inputs (K>=2 fact
                        sentences, explicit fact boundaries) write fact j into its OWN
                        dedicated memory slot j (slot j = token j of the frozen bank write
                        of fact sentence j; absent slots zero); single-fact inputs keep the
                        E11 pooled write unchanged (E11 single-fact retention by construction)
  e12-slot-mem-shuffled CONTROL same slot writer/params/compute, memory from the NEXT
                        example (content control)
  e12-cond-mem-k16      CONTROL widened E11 pooled writer to K=16 memory tokens (same
                        conditional interface, no slot segmentation): raw K capacity vs
                        binding/segmentation
  e12-plain             CONTROL matched plain 2L/8k under the E12 training mix
Read-only refs: E11 e11-cond-mem / e11-cond-mem-shuffled / e11-plain full results
(descriptive), E10 e10-plain / e10-param-plain / e8-p0-obj001 (language + anchor
comparators).

Subcommands
  layout | sanity | build-plan | leakage | audit | snapshot-full | smoke |
  train | val | eval | eval-fact | summarize | dump-config
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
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

import plastic_8k as p8  # noqa: E402
import plastic_8k_2l as m2  # noqa: E402
import plastic_8k_2l_e10 as e10  # noqa: E402
import plastic_8k_2l_e10c as e10c  # noqa: E402
import stats_conventions as sc  # noqa: E402
from memory_tokens import MemoryTokenBank  # noqa: E402

# --------------------------------------------------------------------- identity / paths
CARD = "t_6924547d"
PARENT_E11_CARD = "t_16d3eebf"
PARENT_E10C_CARD = "t_1609c630"
PARENT_E10B_CARD = "t_93285871"
PARENT_E10_CARD = "t_5651a6d6"
PARENT_E8_CARD = "t_9baf70e6"
PARENT_E8B_CARD = "t_25452719"
PARENT_2L_CARD = m2.CARD_2L
PROTOCOL = "plastic_8k_2l_e12_protocol.md"
MODULE = "plastic_8k_2l_e12.py"

ART = ROOT / "runs" / "plastic_8k_2l_e12"
FAST_DIR = ART / "fast"
FULL_DIR = ART / "full"
FULL_SNAP_DIR = ART / "full_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e12.json"
LEAK_PATH = ART / "leakage_e12.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e12.json"
PLAN_NPZ = ART / "e12_plan_train.npz"
PLAN_META = ART / "plan_meta.json"

# read-only E11 parent (the frozen E11 evaluation suites + plan + results are NEVER modified)
E11_ART = ROOT / "runs" / "plastic_8k_2l_e11"
E11_PLAN_NPZ = E11_ART / "e11_plan_train.npz"
E11_PLAN_META = E11_ART / "plan_meta.json"
E11_FULL_RESULTS = ROOT / "plastic_8k_2l_e11_results_full.json"
E11_FULL_MD = ROOT / "plastic_8k_2l_e11_results_full.md"
E11_FAST_RESULTS = ROOT / "plastic_8k_2l_e11_results_fast.json"
E11_PROTOCOL = ROOT / "plastic_8k_2l_e11_protocol.md"
E11_MODULE = ROOT / "plastic_8k_2l_e11.py"
E11_CONFIG = ROOT / "configs" / "plastic_8k_2l_e11.json"
E11_READING = "MEMTOKEN_MULTIFACT_FAILED"

# read-only E10c / E10b / E10 parent results (never modified)
E10C_FULL_RESULTS = ROOT / "plastic_8k_2l_e10c_results_full.json"
E10C_FULL_MD = ROOT / "plastic_8k_2l_e10c_results_full.md"
E10C_FAST_RESULTS = ROOT / "plastic_8k_2l_e10c_results_fast.json"
E10B_FULL_RESULTS = ROOT / "plastic_8k_2l_e10b_results_full.json"
E10_FULL_RESULTS = ROOT / "plastic_8k_2l_e10_results_full.json"
E10_FAST_RESULTS = ROOT / "plastic_8k_2l_e10_results_fast.json"
E10_FAST_EVAL_DIR = ROOT / "runs" / "plastic_8k_2l_e10" / "fast" / "evals"
E10_FAST_FACT_DIR = ROOT / "runs" / "plastic_8k_2l_e10" / "fast" / "fact_evals"
E10_PLAIN_REF = "e10-plain"
E10_PARAM_PLAIN_REF = "e10-param-plain"
E8_PLAIN_REF = "e8-p0-obj001"
E8_FULL_RESULTS = ROOT / "plastic_8k_2l_e8_results_full.json"
E8_PLAIN_FAST_BPB = 2.27627
E10_FAST_PLAIN_BPB = 2.27801
E10C_READING = "SELECTIVE_MEMTOKEN_LANGUAGE_CANDIDATE_REPLICATED"
E10C_PRIMARY_TEST_TOP1 = 0.9950
E10C_PRIMARY_LM_BLOCK_BPB = 1.56651

# frozen E10 anchor taskbed (read-only; the E10b/E10c early-fact suites)
ANCHOR_VAL = e10.SUITE_VAL
ANCHOR_TEST = e10.SUITE_TEST
E10_PLAN_META = e10.PLAN_META

# --------------------------------------------------------------------- constants
VOCAB, CTX, D_MODEL, N_LAYERS = p8.VOCAB, p8.CTX, p8.D_MODEL, m2.N_LAYERS
N_HEADS = m2.N_HEADS
SEED = 20261227                                   # E12 model init seed (all arms)
DATA_SEED = p8.DATA_SEED                          # 20261224 frozen data / windows
PLAN_SEED = 20261228                              # E12 plan build seed
SUITE_SEED = 20261229                             # E12 suite-side seed (suites = frozen E11)
assert SEED == 20261227 and DATA_SEED == 20261224 and PLAN_SEED == 20261228
assert SUITE_SEED == 20261229
NTP_SLOTS = p8.NTP_SLOTS                          # 8
NTP_TOKENS_PER_STEP = NTP_SLOTS * CTX             # 2,048
TOKENS_PER_STEP = p8.TOKENS_PER_STEP              # 4,096 (nominal budget unit)
D_FF = 1536

K_TOKENS = 8
K_TOKENS_WIDE = 16
BANK_RANK = 64
BANK_MAX_POS = 64
BANK_ADDED_PARAMS = 227840
MEM_POS_PARAMS = K_TOKENS * D_MODEL               # 3,072
MEM_POS_INIT_STD = 0.02
ADDED_PARAMS = BANK_ADDED_PARAMS + MEM_POS_PARAMS  # 230,912
PLAIN_PARAMS = 6786816
TOTAL_PARAMS = PLAIN_PARAMS + ADDED_PARAMS        # 7,017,728
WIDE_BANK_ADDED_PARAMS = 430592                   # MemoryTokenBank(384, n_tokens=16, rank=64, max_pos=64)
WIDE_MEM_POS_PARAMS = K_TOKENS_WIDE * D_MODEL     # 6,144
WIDE_ADDED_PARAMS = WIDE_BANK_ADDED_PARAMS + WIDE_MEM_POS_PARAMS  # 436,736
WIDE_TOTAL_PARAMS = PLAIN_PARAMS + WIDE_ADDED_PARAMS  # 7,223,552
MEM_CTX = 768                                     # writer allowed preceding span (tokens)
WRITER_SPAN = MEM_CTX
EARLY_GAP = 256                                   # E10 anchor gap / tail-filler length
LAM_FACT = 0.01
PLAN_STEPS = 34179
CLUSTER_SPAN = e10.CLUSTER_SPAN                   # 8192

PLACE_POOL = e10.PLACE_POOL
TRAIN_NAMES = e10.TRAIN_NAMES
TEST_NAMES = e10.TEST_NAMES
TRAIN_OBJECTS = e10.TRAIN_OBJECTS
TEST_OBJECTS = e10.TEST_OBJECTS
NAT_QUERY = e10.NAT_QUERY
NOTE_PREFIX = e10.NOTE_PREFIX

# --------------------------------------------------------------------- E11 templates
# (pre-registered exact strings; training template set and held-out template set disjoint)
T_FACT_POSS = "{name}'s {obj} is kept in the {gold}."
T_QUERY_POSS = "{name}'s {obj} is kept in the"
# training-only varied (fact, query) template pairs (E11 mix; never used in any E11 suite)
TRAIN_VARIED = (
    ("{name} hid the {obj} inside the {gold}.", "Where did {name} hide the {obj}? It was in the"),
    ("{name} put the {obj} in the {gold} long ago.", "The {obj} that {name} put away was left in the"),
    ("There is a {obj} of {name} in the {gold}.", "Which place has the {obj} of {name}? The"),
    ("The {obj} belonging to {name} lies in the {gold}.", "The {obj} belonging to {name} lies in the"),
)
# held-out query templates (axis 1; eval-only; never in training)
HELDOUT_QUERY = (
    "Where was {name}'s {obj} kept? In the",
    "The {obj} of {name} was kept in the",
    "{name}'s {obj} was stored inside the",
    "In which place was {name}'s {obj} kept? The",
    "You will find {name}'s {obj} in the",
    "{name} kept the {obj} in the",
    "The place where {name}'s {obj} was kept is the",
    "Looking for {name}'s {obj}, you should go to the",
)
TRAIN_QUERY_TEMPLATE_SET = (T_QUERY_POSS,) + tuple(q for _, q in TRAIN_VARIED) + (NAT_QUERY,)
TRAIN_FACT_TEMPLATE_SET = (T_FACT_POSS,) + tuple(f for f, _ in TRAIN_VARIED)
_ALL_HELD = set(HELDOUT_QUERY)
assert not (_ALL_HELD & set(TRAIN_QUERY_TEMPLATE_SET)), "held-out query template overlaps train"
assert len(set(HELDOUT_QUERY)) == 8 and len(set(TRAIN_VARIED)) == 4

# --------------------------------------------------------------------- E12 training mix (5 slots / step)
SLOT_SYN = "syn_poss"
SLOT_NAT = "nat"
SLOT_MULTI = "multi"
SLOT_VARIED = "varied"
SLOT_GAP = "gap"
TRAIN_SLOT_NAMES = (SLOT_SYN, SLOT_NAT, SLOT_MULTI, SLOT_VARIED, SLOT_GAP)
N_FACT_SLOTS = len(TRAIN_SLOT_NAMES)              # 5
# slot 2 curriculum: 5-way cycle by step s % 5 (multi K=2/4/8 + same-entity/same-object distractors)
SLOT2_KINDS = ("multi_k2", "multi_k4", "multi_k8", "distract_entity", "distract_object")
MULTI_TRAIN_K = (2, 4, 8)                         # k_f for the multi_k* kinds
SLOT2_CYCLE = 5
TRAIN_GAPS = (64, 192, 448)                       # slot 4 gap g = TRAIN_GAPS[s % 3]
TRAIN_GAP_WINDOW = 704                            # candidate-free filler window (448 + 256 tail)
TRAIN_GAP_TAIL_START = 448
VAR_TEMPLATE_CYCLE = 4

# --------------------------------------------------------------------- E12 eval suites = frozen E11 suites (READ-ONLY)
SUITE_ANCHOR = "anchor"                           # frozen E10b test suite (600; read-only)
SUITE_AXIS1 = "axis1"                             # held-out query templates (320 = 8 x 40)
SUITE_AXIS2 = "axis2"                             # multi-fact K in {1,2,4,8} x 200
SUITE_AXIS3_GAP = "axis3_gap"                     # gap buckets {0,64,192,448,704} x 120
SUITE_AXIS3_DISTRACT = "axis3_distract"           # same-entity / same-object distractors x 200
SUITE_AXIS4 = "axis4"                             # natural prose query (200)
SUITES_E11 = (SUITE_AXIS1, SUITE_AXIS2, SUITE_AXIS3_GAP, SUITE_AXIS3_DISTRACT, SUITE_AXIS4)
SUITES_EVAL = (SUITE_ANCHOR,) + SUITES_E11
SUITE_FILE = {s: E11_ART / f"e11_suite_{s}.jsonl" for s in SUITES_E11}
SUITE_SHA256 = {
    SUITE_AXIS1: "4c87eca5bbd3a3bab4c768bd488115b092d41a49b2672c552351da3bfb400a78",
    SUITE_AXIS2: "ebb4a8c6ab313eeb4e56a55066e6e832cceca4118ffc3ce5de8f441d189e3a1a",
    SUITE_AXIS3_GAP: "77cdb391ab25463400a29044825cd93491526cfd6d21ce63bf913e200d26510a",
    SUITE_AXIS3_DISTRACT: "5ab5b6149b42ff4e06f0ee4872182dae4c308f03a5e670b881b91ea3b1427442",
    SUITE_AXIS4: "3dd86395f530d7045f5f3d6439878fe7b8b40a6c16c55bfd32f1fcd5acf85b32",
}
SUITE_N = {SUITE_ANCHOR: 600, SUITE_AXIS1: 320, SUITE_AXIS2: 800, SUITE_AXIS3_GAP: 600,
           SUITE_AXIS3_DISTRACT: 400, SUITE_AXIS4: 200}
AXIS1_PER_TEMPLATE = 40
AXIS2_KS = (1, 2, 4, 8)
AXIS2_PER_K = 200
AXIS3_GAPS = (0, 64, 192, 448, 704)
AXIS3_PER_GAP = 120
AXIS3_DISTRACT_KINDS = ("distract_entity", "distract_object")
AXIS3_DISTRACT_PER_KIND = 200
AXIS4_N = 200
NATQUERY_SUFFIX = NAT_QUERY
NATQUERY_SEP = " "
AXIS4_TRIALS_PER_SENTENCE = 96
AXIS4_WINDOW = 80
MAX_SEG_TOKENS = 64                               # slot-writer pool_pos agreement (fact sentences <= 64 tok)

# --------------------------------------------------------------------- arms
PRIMARY = "e12-slot-mem"
SHUFFLED = "e12-slot-mem-shuffled"
WIDE = "e12-cond-mem-k16"
PLAIN = "e12-plain"
ARMS = (PRIMARY, SHUFFLED, WIDE, PLAIN)
MEM_ARMS = (PRIMARY, SHUFFLED, WIDE)

ARM_SPECS = {
    PRIMARY: {"kind": "cond", "mode": "mem", "write": "slot", "k_tokens": K_TOKENS,
              "ntp_memory": False, "d_ff": D_FF, "base": "2l-p0",
              "role": "PRIMARY slot-resolved multi-fact memory (E11 pooled single-fact write)",
              "params": TOTAL_PARAMS, "added_params": ADDED_PARAMS,
              "desc": "2L/8k + MemoryTokenBank(384, K=8, rank=64, max_pos=64) + dedicated "
                      "mem_pos [8,384]; single-fact writer inputs (m=1 segment) keep the E11 "
                      "pooled write (8 tokens); multi-fact writer inputs (m>=2 fact sentences, "
                      "explicit facts) write fact j into dedicated slot j (token j of the "
                      "bank write of fact sentence j; absent slots zero); memory prepended "
                      "ONLY on the retrieval-query path; NTP and standard ruler eval run the "
                      "trained plain LM path"},
    SHUFFLED: {"kind": "cond", "mode": "shuffled", "write": "slot", "k_tokens": K_TOKENS,
               "ntp_memory": False, "d_ff": D_FF, "base": "2l-p0",
               "role": "CONTROL (shuffled-memory content control): same slot writer/params/"
                      "compute, memory written from another example",
               "params": TOTAL_PARAMS, "added_params": ADDED_PARAMS,
               "desc": "identical to e12-slot-mem except memory comes from another example "
                       "(fact-batch roll by 1; next task at eval), same slot-resolved rule"},
    WIDE: {"kind": "cond", "mode": "mem", "write": "pooled", "k_tokens": K_TOKENS_WIDE,
           "ntp_memory": False, "d_ff": D_FF, "base": "2l-p0",
           "role": "CONTROL (widened E11 pooled writer K=16, no slot segmentation): raw K "
                  "capacity vs binding/segmentation",
           "params": WIDE_TOTAL_PARAMS, "added_params": WIDE_ADDED_PARAMS,
           "desc": "identical to E11 e11-cond-mem except the pooled writer bank has K=16 "
                   "memory tokens (MemoryTokenBank(384, n_tokens=16, rank=64, max_pos=64), "
                   "430,592 params) + mem_pos [16,384] (6,144); the whole writer input is "
                   "pooled into 16 memory tokens (no fact segmentation); +205,824 params vs "
                   "the K=8 arms (1.0293x)"},
    PLAIN: {"kind": "plain", "mode": "plain", "write": "none", "k_tokens": 0,
            "ntp_memory": False, "d_ff": D_FF, "base": "2l-p0",
            "role": "CONTROL (matched plain LM under the E12 mix): no memory interface, same "
                    "plan / objective / steps / seed",
            "params": PLAIN_PARAMS, "added_params": 0,
            "desc": "plain 2L/8k (m2.TwoLLM, 6,786,816 params, no bank, no mem_pos); trained "
                    "on the same 5-slot E12 plan with CE_fact via plain query logits"},
}

RULER_MODE_STD = {PRIMARY: "plain", SHUFFLED: "plain", WIDE: "plain", PLAIN: "plain"}
RULER_PLUGS = {PRIMARY: ("memoff", "forced_mem"), SHUFFLED: ("memoff",), WIDE: ("memoff",),
               PLAIN: ("memoff",)}
RULER_PLUG_MODE = {"memoff": "plain", "forced_mem": "mem"}
RULER_MODE_DESC = {
    "plain": "plain LM forward, no memory tokens (p8.StreamScorer-equivalent chunk forwards; "
             "the E10b/E10c/E11/E12 standard eval path)",
    "mem": "chunk a>0 preceded by K=8 memory tokens written from ids[max(0,a-768):a] of the "
           "same sequence at the dedicated memory positions; chunk a==0 is plain",
}
RULER_PLUG_DESC = {
    "memoff": "memory tokens omitted (plain forward of the same checkpoint; for every E12 arm "
              "identical to its standard plain-path evaluation)",
    "forced_mem": "FORCED-memory stress diagnostic: K=8 memory tokens written from the "
                  "preceding up-to-768 chunk tokens force-prepended to every ruler chunk a>0 "
                  "(e12-slot-mem checkpoint, pooled single-segment write; descriptive only)",
}

FACT_MODES = {
    PRIMARY: ("memory", "memoff", "shuffled_eval", "stale_eval"),
    SHUFFLED: ("learned", "memoff"),
    WIDE: ("memory", "memoff", "shuffled_eval", "stale_eval"),
    PLAIN: ("truncated", "note"),
}
FACT_MODE_DESC = {
    "memory": "learned memory tokens written from the task's writer input (slot-resolved for "
              "multi-fact / distractor inputs with K>=2 fact sentences; E11 pooled write for "
              "single-fact inputs) at the dedicated memory positions",
    "learned": "the arm's learned interface (shuffled conditional arm: memory written from "
               "the NEXT task's writer input with the same slot-resolved rule)",
    "shuffled_eval": "memory written from the NEXT task's writer input (content-control plug)",
    "stale_eval": "memory written from the task's in-context STALE / distractor fact segment "
                  "(same-entity / other-fact sentence, single segment -> pooled write) when "
                  "one exists (axis2 K>=2, axis3_distract); otherwise NEXT task's writer input",
    "memoff": "memory tokens omitted (plain forward of the query only)",
    "truncated": "plain LM over the last 256 tokens of writer_input + tail-filler + query "
                 "(no memory interface)",
    "note": "plain LM with the fact/context text given as an external note: "
            "'Earlier passage: <notes_text>\\n<query_text>' (last 256 tokens)",
}

# --------------------------------------------------------------------- budgets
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
           "semantic evidence about the E12 multi-fact repair."),
    FULL: ("E12 MULTI-FACT BINDING/CAPACITY REPAIR at the pre-registered seed 20261227: 4 new "
           "arms (e12-slot-mem / e12-slot-mem-shuffled / e12-cond-mem-k16 / e12-plain) on the "
           "2L/8k skeleton + frozen E11 evaluation suites (read-only), trained from scratch on "
           "the pre-registered 5-slot E12 mix (slot 2 = multi K=2/4/8 + distract_entity + "
           "distract_object; 34,179 steps x 4,096 = 139,997,184 tokens/arm) and evaluated on "
           "the frozen E10b anchor + the frozen E11 suites (axis1 320 / axis2 800 / axis3_gap "
           "600 / axis3_distract 400 / axis4 200) + the frozen 8k ruler v1 language-health "
           "guard; single-seed PILOT; no 6L/8k port; honest negative accepted."),
}

# --------------------------------------------------------------------- pre-registered statistics
N_BOOT = 4000
FACT_FLOOR = 0.30
ANCHOR_TOP1_MIN = 0.90
LANG_NI_MARGIN_BPB = 0.02
ATTN_UNUSED_MASS = 0.02
MEM_NORM_MIN = 0.01
FAST_BPB_TOL = 0.03
# per-suite top-1 target thresholds (UNCHANGED from E11: axis 1 / axis 2 / axis 3 / axis 4)
THRESH_AXIS1 = 0.60
THRESH_AXIS2 = {1: 0.90, 2: 0.80, 4: 0.60, 8: 0.40}
THRESH_AXIS3_GAP = {0: 0.90, 64: 0.80, 192: 0.80, 448: 0.80, 704: 0.60}
THRESH_AXIS3_DISTRACT = {"distract_entity": 0.70, "distract_object": 0.70}
THRESH_AXIS4 = 0.60
COLLISION_MAX_AXIS2_K8 = 0.20
COLLISION_MAX_DISTRACT = 0.15
# controls compared per suite/subset (Holm within family; 4 comparisons)
SUITE_CONTROLS = ("vs_shuffled_arm", "vs_plain_truncated", "vs_own_memoff", "vs_plain_note")
HOLM_M_SUITE = 4
HOLM_M_ANCHOR = 5
HOLM_M_LM = 6
HOLM_M_HARM = 4
HOLM_M_RECALL = 3
HOLM_M_STRESS = 3

READ_GENERALIZES = "MULTIFACT_MEMTOKEN_GENERALIZES_CANDIDATE"
READ_LANG_HARM = "MULTIFACT_LANGUAGE_HARM"
READ_ANCHOR_FAILED = "MULTIFACT_ANCHOR_FAILED"
READ_SINGLEFACT_REGRESSION = "MULTIFACT_SINGLEFACT_REGRESSION"
READ_K16_ONLY = "MULTIFACT_K16_ONLY"
READ_BINDING_FAILED = "MULTIFACT_BINDING_FAILED"
READ_SLOT_MEM_FAILED = "MULTIFACT_SLOT_MEM_FAILED"
READ_UNCLEARED = "MULTIFACT_CONTROLS_UNCLEARED"
READ_ALL = (READ_GENERALIZES, READ_LANG_HARM, READ_ANCHOR_FAILED,
            READ_SINGLEFACT_REGRESSION, READ_K16_ONLY, READ_BINDING_FAILED,
            READ_SLOT_MEM_FAILED, READ_UNCLEARED)
FAST_GATE_OK = "FAST_GATE_PASSED_RUN_FULL_ON_RENTAL"
FAST_GATE_FAIL = "TASK_NOT_LEARNED_AT_FAST_OR_GATE_FAILED"

NO_HARM_FAMILIES = ("cloze_open", "cloze_mc", "recall_near")
ANCHOR_COMPARISONS = (
    (PRIMARY, "memory", SHUFFLED, "learned",
     "F-A slot-mem vs shuffled-memory conditional arm (content control)", "paired"),
    (PRIMARY, "memory", E10_PARAM_PLAIN_REF, "truncated",
     "F-B slot-mem vs read-only E10 param-matched plain e10-param-plain", "e10ref"),
    (PRIMARY, "memory", E10_PLAIN_REF, "truncated",
     "F-C slot-mem vs read-only E10 plain 2L/8k baseline e10-plain", "e10ref"),
    (PRIMARY, "memory", E10_PLAIN_REF, "note",
     "F-D slot-mem vs read-only E10 external-note prompt baseline e10-plain[note]", "e10ref"),
    (PRIMARY, "memory", PRIMARY, "memoff",
     "F-E slot-mem learned vs own memory-off plug (memory readout effect)", "paired"),
)
LM_COMPARISONS = (
    (PRIMARY, E10_PLAIN_REF, "L-A slot-mem (standard plain path) vs read-only e10-plain"),
    (PRIMARY, E10_PARAM_PLAIN_REF, "L-B slot-mem (standard plain path) vs read-only e10-param-plain"),
    (SHUFFLED, E10_PLAIN_REF, "L-C slot-mem-shuffled (standard plain path) vs read-only e10-plain"),
    (WIDE, E10_PLAIN_REF, "L-D cond-mem-k16 (standard plain path) vs read-only e10-plain"),
    (WIDE, E10_PARAM_PLAIN_REF, "L-E cond-mem-k16 (standard plain path) vs read-only e10-param-plain"),
    (PLAIN, E10_PLAIN_REF, "L-F e12-plain (matched plain control) vs read-only e10-plain"),
)
RECALL_COMPARISONS = (
    (PRIMARY, E10_PLAIN_REF, "R-A cond-mem vs read-only e10-plain"),
    (PRIMARY, E10_PARAM_PLAIN_REF, "R-B cond-mem vs read-only e10-param-plain"),
    (PRIMARY, E8_PLAIN_REF, "R-C cond-mem vs read-only E8 plain e8-p0-obj001 (point only)"),
)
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

# --------------------------------------------------------------------- read-only parent hashes
FROZEN_SHA256 = dict(e10.FROZEN_SHA256)
FROZEN_V1_TASKS_SHA = e10.FROZEN_V1_TASKS_SHA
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
    # ---- E10c read-only parent (replicated interface; interface-unchanged check) ----
    "plastic_8k_2l_e10c.py": "0a7b8bb71237f38399fbcd5e20803bfed192a3374a732305da65cca3f71709dd",
    "plastic_8k_2l_e10c_protocol.md": "ba6fb94bac740158330498a6c6e6cc4510782b45b73cbd89e2c3f4048106f72c",
    "configs/plastic_8k_2l_e10c.json": "e825041bc0a8366f313e760684c1519b474981118547bb438591da32790b8b32",
    "plastic_8k_2l_e10c_results_full.json": "70e2ce7a4b652090b4f02d1d83433551e708252d6de925a2623a430ebd49fea2",
    "plastic_8k_2l_e10c_results_full.md": "ecaaffb352572b84731847b8109940471ac9b31fc243d7a0b0c75a83be87d300",
    "plastic_8k_2l_e10c_results_fast.json": "4f90b8845bb619dae6c46fe624b37bae8c5b73a6e887fc94e3441ba578782431",
    # ---- E11 read-only parent (frozen suites re-used read-only; interface-unchanged proof) ----
    "plastic_8k_2l_e11.py": "bfdccef6f3fec846e5a5fdc3a6b77822abcfb3ad2759e5939daf5b47efc4f5ec",
    "plastic_8k_2l_e11_protocol.md": "e5b169d589b10025c9633a6382d047ceda5fd5f69aac3f69212662726aca3ccf",
    "configs/plastic_8k_2l_e11.json": "a2a38780dd5dbdbd07ac978985e1d4a2a1d8dc660369051122111f1ed2666df5",
    "plastic_8k_2l_e11_results_fast.json": "38ef5c6cef683bee7a4e52340c1a94c8e34faf8d08d170f305d0d7df882af270",
    "plastic_8k_2l_e11_results_fast.md": "ae14a488997717080ab1009a30434df172c81b3b3cc7e0bf18a84b48cd069dd2",
    "plastic_8k_2l_e11_results_full.json": "58310f62d575fbbd8126efeaa3b3a0758a86db6d6030a8f9d21ebadf9826a0b6",
    "plastic_8k_2l_e11_results_full.md": "9c5c06c7748e10b6156f9365d0800f767a151b6b10a08269e7246c20b3d92f19",
    "runs/plastic_8k_2l_e11/e11_plan_train.npz": "37eaa2e0db55d3b80b6cd4fbc5472c20d258e14c74701504537b2fd0a03426b3",
    "runs/plastic_8k_2l_e11/plan_meta.json": "3ad50ffdb16cbcc12aafb82f92595f6e44b7ff047001ffa0dac8ebcdce0f7130",
    "runs/plastic_8k_2l_e11/e11_suite_axis1.jsonl": "4c87eca5bbd3a3bab4c768bd488115b092d41a49b2672c552351da3bfb400a78",
    "runs/plastic_8k_2l_e11/e11_suite_axis2.jsonl": "ebb4a8c6ab313eeb4e56a55066e6e832cceca4118ffc3ce5de8f441d189e3a1a",
    "runs/plastic_8k_2l_e11/e11_suite_axis3_gap.jsonl": "77cdb391ab25463400a29044825cd93491526cfd6d21ce63bf913e200d26510a",
    "runs/plastic_8k_2l_e11/e11_suite_axis3_distract.jsonl": "5ab5b6149b42ff4e06f0ee4872182dae4c308f03a5e670b881b91ea3b1427442",
    "runs/plastic_8k_2l_e11/e11_suite_axis4.jsonl": "3dd86395f530d7045f5f3d6439878fe7b8b40a6c16c55bfd32f1fcd5acf85b32",
    "tests/test_plastic_8k_2l_e11.py": "47b51326b4edc9faa372cbf018540c0cca61f769961e9bdea24c9f1b8455dfd4",
    "local_plastic_8k_2l_e11_run.sh": "4401a8c2a5b41b2f2ee3e9bb716f42e8720ca859f57feb468ac61b810e63c06d",
    "rental_e11_run.sh": "d6e190b1ec63744ad481f885f84d50c5af239a75c9fb7dfae58bebbe81e84422",
    "build_e11_rental_bundle.sh": "c3ef5cd27753f2fcf4cec4515a55f62a6bc3efc24b7d7a8184e0088c09eaaddc",
})

# init digests (sha256 over sorted state_dict tensors)
E10C_INIT_DIGEST_20261225 = "8a46c643dd9496904d254f2e1945d852c02b679831fe5c792b0cac80c1401f06"
E11_INIT_DIGEST_20261226 = "5a28d19814e4dd06175ca1dd05b19137b8989519141dc6478b4ce31bcc326563"
M2_PLAIN_INIT_DIGEST_20261226 = "f8f3252fea2f1a55a34560579db4d34f7ce554b1843727f7744aa45a6110f295"
E12_INIT_DIGEST_20261227 = "5f32883dbbad114fa1158d0b6ab70cda3a70e9e23b9b55fcdf2c3f2446e56acd"
E12_WIDE_INIT_DIGEST_20261227 = "ac6eed0bf2cac18b74b6a7e0758fe8d492aea98beb8705c81b72e30c7257cacc"
M2_PLAIN_INIT_DIGEST_20261227 = "3fbb43b847864d60bd8d4f1a5698710b0550f8c638baedee9aed39f4ba2fa3de"


def _backbone_digest(model) -> str:
    """sha256 over sorted state_dict tensors EXCLUDING mem_pos (backbone-only digest)."""
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        if k.startswith("mem_pos"):
            continue
        t = sd[k].detach().float().contiguous()
        h.update(k.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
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
    return (ROOT / f"plastic_8k_2l_e12_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e12_results_{budget}.md")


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


# ===================================================================== taskbed: tokenizer helpers
def tokenizer():
    return e10.tokenizer()


def place_id_list():
    return e10.place_id_list()


_ENC_CACHE = {}


def _enc(text: str):
    """Cached BPE encode (list of ints, fresh copy per call)."""
    v = _ENC_CACHE.get(text)
    if v is None:
        v = [int(x) for x in e10._enc(text)]
        if len(_ENC_CACHE) < 500000:
            _ENC_CACHE[text] = v
    return list(v)


def _absent_places(tokens):
    present = e10._present_places(tokens)
    return [i for i in range(len(PLACE_POOL)) if i not in present]


_SH_CACHE = {}


def _heldout_shingles_cached():
    if "sh" not in _SH_CACHE:
        _SH_CACHE["sh"] = p8.heldout_shingles()
    return _SH_CACHE["sh"]


def _shingle_hit(seq) -> bool:
    return e10._seq_hits(_heldout_shingles_cached(), [int(x) for x in seq])


_TRAIN_SH = {}


def _train_bin_shingles():
    """Sorted uint64 array of ALL 16-shingles of train.bin (built once per process, ~30-60 s).

    Used only by the E11 suite builder to redraw val.bin filler windows / prose sentences that
    accidentally reproduce train.bin text (the frozen corpus_v2 Gutenberg split contains a few
    duplicate editions across val and train books, so a raw val window can share 16-grams with
    train.bin).  No disk cache; not needed at train/eval time.
    """
    if "sh" not in _TRAIN_SH:
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        parts = []
        CH = 4_000_000
        for start in range(0, len(mm), CH):
            end = min(len(mm), start + CH + p8.SHINGLE_K)
            arr = np.asarray(mm[start:end], dtype=np.uint64)
            if len(arr) >= p8.SHINGLE_K:
                parts.append(p8.window_hashes(arr, p8.SHINGLE_K))
        _TRAIN_SH["sh"] = np.unique(np.concatenate(parts))
    return _TRAIN_SH["sh"]


def _train_hit(seq) -> bool:
    """True iff any 16-shingle of `seq` occurs in train.bin."""
    arr = np.asarray([int(x) for x in seq], dtype=np.uint64)
    if len(arr) < p8.SHINGLE_K:
        return False
    sh = _train_bin_shingles()
    ws = p8.window_hashes(arr, p8.SHINGLE_K)
    pos = np.clip(np.searchsorted(sh, ws), 0, len(sh) - 1)
    return bool((sh[pos] == ws).any())


def _draw_train_window(mm, boundaries, rng, length, need_absent):
    """Draw a candidate-free window of `length` tokens from the frozen train stream."""
    for _ in range(64):
        bk = boundaries[int(rng.integers(len(boundaries)))]
        lo, hi = int(bk["tok_start"]), int(bk["tok_end"])
        if hi - lo <= length + 32:
            continue
        off = int(rng.integers(lo, hi - length - 8))
        w = np.asarray(mm[off:off + length], dtype=np.int64)
        absent = _absent_places(w)
        if len(absent) >= need_absent:
            return [int(x) for x in w], absent, off, int(bk["book_id"])
    raise RuntimeError(f"could not draw a candidate-free train window (len={length})")


class _ValGrids:
    """Disjoint candidate-free val.bin filler windows (per length) from shuffled grids."""

    def __init__(self, vm):
        self.vm = vm
        self._g = {}

    def _grid(self, length):
        if length not in self._g:
            n_val = len(self.vm)
            grid = np.arange(0, n_val - length - 8, 256, dtype=np.int64)
            rng = np.random.default_rng([DATA_SEED, SUITE_SEED, 911, int(length)])
            order = rng.permutation(len(grid))
            self._g[length] = {"grid": grid, "order": order, "ptr": [0]}
        return self._g[length]

    def draw(self, length, need_absent, rng=None, train_clean=False):
        g = self._grid(length)
        while g["ptr"][0] < len(g["order"]):
            off = int(g["grid"][int(g["order"][g["ptr"][0]])])
            g["ptr"][0] += 1
            w = np.asarray(self.vm[off:off + length], dtype=np.int64)
            if train_clean and _train_hit(w):
                continue
            absent = _absent_places(w)
            if len(absent) >= need_absent:
                return [int(x) for x in w], absent, off
        raise RuntimeError(f"val filler grid exhausted (len={length})")


def _cand_order(absent, rng, gold_i, n_other=3, exclude=()):
    """gold + n_other distinct places from `absent` (excluding `exclude`) -> (cand_order, ans)."""
    rest = [int(x) for x in absent if int(x) != int(gold_i) and int(x) not in set(exclude)]
    if len(rest) < n_other:
        return None
    pick = rng.choice(len(rest), size=int(n_other), replace=False)
    others = [rest[int(k)] for k in pick]
    order = [int(gold_i)] + others
    perm = rng.permutation(4).tolist()
    cand_order = [order[int(k)] for k in perm]
    ans = int(cand_order.index(int(gold_i)))
    return cand_order, ans


def _task(suite, tid, kind, cluster, template, K, gap, w_ids, q_ids, b_ids, cand_order, ans,
          gold_i, notes_text, query_text, collision_idxs=None, stale_w_ids=None, meta=None):
    pid = place_id_list()
    return {"id": tid, "suite": suite, "kind": kind, "cluster": str(cluster), "book": str(cluster),
            "template": str(template), "K": int(K), "gap": int(gap),
            "w_ids": [int(x) for x in w_ids], "q_ids": [int(x) for x in q_ids],
            "b_ids": [int(x) for x in b_ids],
            "cand_ids": [int(pid[int(i)]) for i in cand_order],
            "cand_words": [PLACE_POOL[int(i)] for i in cand_order],
            "answer": int(ans), "gold": PLACE_POOL[int(gold_i)], "gold_i": int(gold_i),
            "notes_text": str(notes_text), "query_text": str(query_text),
            "collision_idxs": [int(x) for x in (collision_idxs or [])],
            "stale_w_ids": ([int(x) for x in stale_w_ids] if stale_w_ids is not None else None),
            "meta": dict(meta or {})}


# ===================================================================== E12 train plan builder
def build_e12_plan(steps: int = PLAN_STEPS, verbose: bool = True) -> dict:
    """Deterministic frozen E12 train plan: 5 slots per step (see protocol §4).

    slot 0 syn_poss: single synthetic possessive (E10b template), TRAIN names/objects, A only
    slot 1 nat     : E10b natural early-fact sentence from the frozen train stream, NAT_QUERY
    slot 2 multi   : 5-way cycle kind = s % 5: multi_k2 / multi_k4 / multi_k8 (k simultaneous
                     possessive facts, distinct (name,obj) pairs and distinct place values,
                     random target) / distract_entity (2 facts same name, different objects) /
                     distract_object (2 facts same obj, different names)
    slot 3 varied  : single synthetic with one of 4 training-only varied (fact, query) pairs
    slot 4 gap     : single synthetic possessive, writer input = A + g filler tokens,
                     g in {64,192,448} = TRAIN_GAPS[s % 3], 704-token candidate-free window
    Every training stream (A + filler + Q, incl. the 704-token gap window) is checked to
    contain ZERO held-out 8k-dev 16-token shingles (p8.heldout_shingles).
    """
    tok = tokenizer()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    boundaries = _read_json(p8.BOUNDARIES_PATH)["boundaries"]
    sh = p8.heldout_shingles()
    pairs = [(ni, oi) for ni in range(len(TRAIN_NAMES)) for oi in range(len(TRAIN_OBJECTS))]

    syn = {"name": np.zeros(steps, np.int16), "obj": np.zeros(steps, np.int16),
           "gold": np.zeros(steps, np.int16), "cand": np.zeros((steps, 4), np.int16),
           "ans": np.zeros(steps, np.int16), "b_off": np.zeros(steps, np.int64),
           "book": np.zeros(steps, np.int64)}
    nat = {"sent_ids": np.zeros((steps, 64), np.int16), "sent_len": np.zeros(steps, np.int16),
           "gold": np.zeros(steps, np.int16), "cand": np.zeros((steps, 4), np.int16),
           "ans": np.zeros(steps, np.int16), "b_off": np.zeros(steps, np.int64),
           "book": np.zeros(steps, np.int64), "sent_off": np.zeros(steps, np.int64)}
    mul = {"kind": np.zeros(steps, np.int8), "k": np.zeros(steps, np.int16),
           "names": np.zeros((steps, 8), np.int16), "objs": np.zeros((steps, 8), np.int16),
           "golds": np.zeros((steps, 8), np.int16), "target": np.zeros(steps, np.int16),
           "cand": np.zeros((steps, 4), np.int16), "ans": np.zeros(steps, np.int16),
           "b_off": np.zeros(steps, np.int64), "book": np.zeros(steps, np.int64)}
    var = {"var_i": np.zeros(steps, np.int16), "name": np.zeros(steps, np.int16),
           "obj": np.zeros(steps, np.int16), "gold": np.zeros(steps, np.int16),
           "cand": np.zeros((steps, 4), np.int16), "ans": np.zeros(steps, np.int16),
           "b_off": np.zeros(steps, np.int64), "book": np.zeros(steps, np.int64)}
    gap = {"name": np.zeros(steps, np.int16), "obj": np.zeros(steps, np.int16),
           "gold": np.zeros(steps, np.int16), "cand": np.zeros((steps, 4), np.int16),
           "ans": np.zeros(steps, np.int16), "gap": np.zeros(steps, np.int16),
           "wf_off": np.zeros(steps, np.int64), "book": np.zeros(steps, np.int64)}
    t0 = time.time()
    for s in range(steps):
        # ---- slot 0: single synthetic possessive (E10b train template)
        rng = np.random.default_rng([PLAN_SEED, s, 0])
        ni = int(rng.integers(len(TRAIN_NAMES)))
        oi = int(rng.integers(len(TRAIN_OBJECTS)))
        name, obj = TRAIN_NAMES[ni], TRAIN_OBJECTS[oi]
        q_ids = _enc(T_QUERY_POSS.format(name=name, obj=obj))
        got = None
        for _try in range(32):
            b_ids, absent, off, book = _draw_train_window(mm, boundaries, rng, EARLY_GAP, 4)
            gi = int(absent[int(rng.integers(len(absent)))])
            c = _cand_order(absent, rng, gi)
            if c is None:
                continue
            a_ids = _enc(T_FACT_POSS.format(name=name, obj=obj, gold=PLACE_POOL[gi]))
            if _shingle_hit(a_ids + b_ids + q_ids):
                continue
            got = (gi, c[0], c[1], off, book)
            break
        assert got is not None, f"slot0 build failed at step {s}"
        gi, co, ans, off, book = got
        syn["name"][s], syn["obj"][s], syn["gold"][s] = ni, oi, gi
        syn["cand"][s] = co
        syn["ans"][s], syn["b_off"][s], syn["book"][s] = ans, off, book
        # ---- slot 1: natural early-fact sentence (E10b rule)
        rng = np.random.default_rng([PLAN_SEED, s, 1])
        got = None
        for _try in range(96):
            bk = boundaries[int(rng.integers(len(boundaries)))]
            lo, hi = int(bk["tok_start"]), int(bk["tok_end"])
            if hi - lo < 80:
                continue
            found = e10.find_natural_sentence(tok, mm, lo, hi, rng, trials=8, sh=sh)
            if found is None:
                continue
            s_txt, g_word, a_ids, s_off = found
            gi = PLACE_POOL.index(g_word)
            q_ids = _enc(NAT_QUERY)
            for _ftry in range(32):
                b_ids, absent, off, book = _draw_train_window(mm, boundaries, rng, EARLY_GAP, 4)
                if gi not in absent:
                    continue
                if _shingle_hit(a_ids + b_ids + q_ids):
                    continue
                c = _cand_order(absent, rng, gi)
                if c is None:
                    continue
                got = (a_ids, gi, c[0], c[1], s_off, off, book)
                break
            if got is not None:
                break
        assert got is not None, f"slot1 build failed at step {s}"
        a_ids, gi, co, ans, s_off, off, book = got
        nat["sent_ids"][s, :len(a_ids)] = np.asarray(a_ids, dtype=np.int16)
        nat["sent_len"][s] = len(a_ids)
        nat["gold"][s], nat["cand"][s], nat["ans"][s] = gi, co, ans
        nat["b_off"][s], nat["book"][s], nat["sent_off"][s] = off, book, s_off
        # ---- slot 2: multi-fact / distractor curriculum (kind = s % 5)
        rng = np.random.default_rng([PLAN_SEED, s, 2])
        kind = int(s % SLOT2_CYCLE)
        got = None
        if kind in (0, 1, 2):
            kf = int(MULTI_TRAIN_K[kind])
            need_absent = max(kf, 4)
            for _try in range(32):
                b_ids, absent, off, book = _draw_train_window(mm, boundaries, rng, EARLY_GAP,
                                                              need_absent)
                psel = [int(x) for x in rng.choice(len(pairs), size=kf, replace=False)]
                vals = [int(x) for x in rng.choice(np.asarray(absent), size=kf, replace=False)]
                if len(set(vals)) != kf:
                    continue
                t = int(rng.integers(kf))
                facts = []
                for j in range(kf):
                    n_i, o_i = pairs[psel[j]]
                    facts.append(T_FACT_POSS.format(name=TRAIN_NAMES[n_i], obj=TRAIN_OBJECTS[o_i],
                                                    gold=PLACE_POOL[vals[j]]))
                a_ids = _enc(" ".join(facts))
                n_t, o_t = pairs[psel[t]]
                q_ids = _enc(T_QUERY_POSS.format(name=TRAIN_NAMES[n_t], obj=TRAIN_OBJECTS[o_t]))
                if _shingle_hit(a_ids + b_ids + q_ids):
                    continue
                n_other = min(3, kf - 1)
                others = [j for j in range(kf) if j != t]
                pick = rng.choice(len(others), size=n_other, replace=False)
                ovals = [vals[others[int(q)]] for q in pick]
                rest = [int(x) for x in absent if int(x) not in set(vals)]
                if len(rest) < 3 - n_other:
                    continue
                extra = [rest[int(q)] for q in rng.choice(len(rest), size=3 - n_other,
                                                           replace=False)]
                order = [vals[t]] + ovals + extra
                perm = rng.permutation(4).tolist()
                cand_order = [order[int(q)] for q in perm]
                ans = int(cand_order.index(vals[t]))
                got = (psel, vals, t, cand_order, ans, off, book)
                break
            assert got is not None, f"slot2 multi build failed at step {s}"
            psel, vals, t, co, ans, off, book = got
            mul["kind"][s], mul["k"][s], mul["target"][s] = kind, kf, t
            for j in range(8):
                if j < kf:
                    n_i, o_i = pairs[psel[j]]
                    mul["names"][s, j], mul["objs"][s, j] = n_i, o_i
                    mul["golds"][s, j] = vals[j]
                else:
                    mul["names"][s, j], mul["objs"][s, j], mul["golds"][s, j] = -1, -1, -1
            mul["cand"][s], mul["ans"][s] = co, ans
            mul["b_off"][s], mul["book"][s] = off, book
        else:
            # same-entity (kind 3) / same-object (kind 4) distractor pair (TRAIN names/objects)
            for _try in range(32):
                b_ids, absent, off, book = _draw_train_window(mm, boundaries, rng, EARLY_GAP, 4)
                vals = [int(x) for x in rng.choice(np.asarray(absent), size=2, replace=False)]
                if len(set(vals)) != 2:
                    continue
                t = int(rng.integers(2))
                if kind == 3:      # distract_entity: same name, different objects
                    ni = int(rng.integers(len(TRAIN_NAMES)))
                    o2 = [int(x) for x in rng.choice(len(TRAIN_OBJECTS), size=2, replace=False)]
                    fpairs = [(ni, o2[0]), (ni, o2[1])]
                else:              # distract_object: same object, different names
                    oi = int(rng.integers(len(TRAIN_OBJECTS)))
                    n2 = [int(x) for x in rng.choice(len(TRAIN_NAMES), size=2, replace=False)]
                    fpairs = [(n2[0], oi), (n2[1], oi)]
                facts = [T_FACT_POSS.format(name=TRAIN_NAMES[n_i], obj=TRAIN_OBJECTS[o_i],
                                            gold=PLACE_POOL[vals[j]])
                         for j, (n_i, o_i) in enumerate(fpairs)]
                a_ids = _enc(" ".join(facts))
                n_t, o_t = fpairs[t]
                q_ids = _enc(T_QUERY_POSS.format(name=TRAIN_NAMES[n_t], obj=TRAIN_OBJECTS[o_t]))
                if _shingle_hit(a_ids + b_ids + q_ids):
                    continue
                other_v = vals[1 - t]
                rest = [int(x) for x in absent if int(x) not in set(vals)]
                if len(rest) < 2:
                    continue
                extra = [rest[int(q)] for q in rng.choice(len(rest), size=2, replace=False)]
                order = [vals[t], other_v] + extra
                perm = rng.permutation(4).tolist()
                cand_order = [order[int(q)] for q in perm]
                ans = int(cand_order.index(vals[t]))
                got = (fpairs, vals, t, cand_order, ans, off, book)
                break
            assert got is not None, f"slot2 distract build failed at step {s}"
            fpairs, vals, t, co, ans, off, book = got
            mul["kind"][s], mul["k"][s], mul["target"][s] = kind, 2, t
            for j in range(8):
                if j < 2:
                    mul["names"][s, j], mul["objs"][s, j] = fpairs[j]
                    mul["golds"][s, j] = vals[j]
                else:
                    mul["names"][s, j], mul["objs"][s, j], mul["golds"][s, j] = -1, -1, -1
            mul["cand"][s], mul["ans"][s] = co, ans
            mul["b_off"][s], mul["book"][s] = off, book
        # ---- slot 3: varied training-only template (single fact)
        rng = np.random.default_rng([PLAN_SEED, s, 3])
        vi = int(s % VAR_TEMPLATE_CYCLE)
        fact_fmt, query_fmt = TRAIN_VARIED[vi]
        ni = int(rng.integers(len(TRAIN_NAMES)))
        oi = int(rng.integers(len(TRAIN_OBJECTS)))
        name, obj = TRAIN_NAMES[ni], TRAIN_OBJECTS[oi]
        q_ids = _enc(query_fmt.format(name=name, obj=obj))
        got = None
        for _try in range(32):
            b_ids, absent, off, book = _draw_train_window(mm, boundaries, rng, EARLY_GAP, 4)
            gi = int(absent[int(rng.integers(len(absent)))])
            c = _cand_order(absent, rng, gi)
            if c is None:
                continue
            a_ids = _enc(fact_fmt.format(name=name, obj=obj, gold=PLACE_POOL[gi]))
            if _shingle_hit(a_ids + b_ids + q_ids):
                continue
            got = (gi, c[0], c[1], off, book)
            break
        assert got is not None, f"slot3 build failed at step {s}"
        gi, co, ans, off, book = got
        var["var_i"][s], var["name"][s], var["obj"][s], var["gold"][s] = vi, ni, oi, gi
        var["cand"][s], var["ans"][s], var["b_off"][s], var["book"][s] = co, ans, off, book
        # ---- slot 4: writer gap (A + g filler) inside the 768-token writer span
        rng = np.random.default_rng([PLAN_SEED, s, 4])
        g = TRAIN_GAPS[s % len(TRAIN_GAPS)]
        ni = int(rng.integers(len(TRAIN_NAMES)))
        oi = int(rng.integers(len(TRAIN_OBJECTS)))
        name, obj = TRAIN_NAMES[ni], TRAIN_OBJECTS[oi]
        q_ids = _enc(T_QUERY_POSS.format(name=name, obj=obj))
        got = None
        for _try in range(32):
            w704, absent, off, book = _draw_train_window(mm, boundaries, rng, TRAIN_GAP_WINDOW, 4)
            gi = int(absent[int(rng.integers(len(absent)))])
            c = _cand_order(absent, rng, gi)
            if c is None:
                continue
            a_ids = _enc(T_FACT_POSS.format(name=name, obj=obj, gold=PLACE_POOL[gi]))
            w_ids = a_ids + w704[:g]
            if len(w_ids) > WRITER_SPAN:
                continue
            if _shingle_hit(a_ids + w704 + q_ids):
                continue
            got = (gi, c[0], c[1], off, book)
            break
        assert got is not None, f"slot4 build failed at step {s}"
        gi, co, ans, off, book = got
        gap["name"][s], gap["obj"][s], gap["gold"][s] = ni, oi, gi
        gap["cand"][s], gap["ans"][s], gap["gap"][s] = co, ans, g
        gap["wf_off"][s], gap["book"][s] = off, book
        if verbose and (s + 1) % 2000 == 0:
            print(f"[e12-plan] train plan {s + 1}/{steps} ({time.time() - t0:.0f}s)", flush=True)
    return {"syn": syn, "nat": nat, "mul": mul, "var": var, "gap": gap, "steps": steps}


def save_e12_plan(plan: dict, manifest: dict):
    ART.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for pre in ("syn", "nat", "mul", "var", "gap"):
        for k, v in plan[pre].items():
            arrays[f"{pre}_{k}"] = v
    arrays["steps"] = np.asarray([plan["steps"]], dtype=np.int64)
    tmp = PLAN_NPZ.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(PLAN_NPZ)
    (ART / "plan_meta.json").write_text(json.dumps(_jsonable(manifest), indent=1),
                                        encoding="utf-8")


def load_e12_plan() -> dict:
    if not PLAN_NPZ.exists():
        raise FileNotFoundError(f"missing frozen E12 train plan {PLAN_NPZ}; run "
                                f"`plastic_8k_2l_e12.py build-plan`")
    d = np.load(PLAN_NPZ, allow_pickle=False)
    plan = {"steps": int(d["steps"][0])}
    for pre in ("syn", "nat", "mul", "var", "gap"):
        plan[pre] = {}
    for k in d.files:
        if k == "steps":
            continue
        pre, name = k.split("_", 1)
        plan[pre][name] = d[k]
    return plan


def e12_tasks_for_step(plan: dict, step: int, mm=None):
    """Materialize the 5 frozen E12 training tasks of a step -> list of dicts (slot order).

    Each task carries `seg_ids`: the per-fact token-encoding segments used by the
    slot-resolved writer.  Single-fact tasks (syn/nat/varied/gap) have seg_ids = [w_ids]
    (one segment -> E11 pooled write); slot 2 multi/distract tasks have K fact-sentence
    segments (each independently BPE-encoded with the frozen bpe_8k).
    """
    i = int(step) % int(plan["steps"])
    pid = place_id_list()
    syn, nat, mul, var, gap = plan["syn"], plan["nat"], plan["mul"], plan["var"], plan["gap"]
    tasks = []
    # slot 0
    name, obj = TRAIN_NAMES[int(syn["name"][i])], TRAIN_OBJECTS[int(syn["obj"][i])]
    gi = int(syn["gold"][i])
    a = _enc(T_FACT_POSS.format(name=name, obj=obj, gold=PLACE_POOL[gi]))
    q = _enc(T_QUERY_POSS.format(name=name, obj=obj))
    co = [int(syn["cand"][i, j]) for j in range(4)]
    tasks.append({"slot": 0, "slot_name": SLOT_SYN, "kind": SLOT_SYN, "w_ids": a, "q_ids": q,
                  "seg_ids": [list(a)],
                  "cand_ids": [int(pid[x]) for x in co], "answer": int(syn["ans"][i]),
                  "cand_words": [PLACE_POOL[x] for x in co],
                  "collision_idxs": [], "meta": {"template": "possessive", "K": 1, "gap": 0}})
    # slot 1
    L = int(nat["sent_len"][i])
    a = [int(x) for x in nat["sent_ids"][i, :L]]
    q = _enc(NAT_QUERY)
    gi = int(nat["gold"][i])
    co = [int(nat["cand"][i, j]) for j in range(4)]
    tasks.append({"slot": 1, "slot_name": SLOT_NAT, "kind": SLOT_NAT, "w_ids": a, "q_ids": q,
                  "seg_ids": [list(a)],
                  "cand_ids": [int(pid[x]) for x in co], "answer": int(nat["ans"][i]),
                  "cand_words": [PLACE_POOL[x] for x in co],
                  "collision_idxs": [], "meta": {"template": "natural", "K": 1, "gap": 0}})
    # slot 2 multi / distractor
    kind_i = int(mul["kind"][i])
    kind_name = SLOT2_KINDS[kind_i]
    kf = int(mul["k"][i])
    t = int(mul["target"][i])
    facts, pairs_l, vals, seg = [], [], [], []
    val_ids = []
    for j in range(kf):
        n_i, o_i = int(mul["names"][i, j]), int(mul["objs"][i, j])
        v = int(mul["golds"][i, j])
        pairs_l.append([TRAIN_NAMES[n_i], TRAIN_OBJECTS[o_i]])
        vals.append(PLACE_POOL[v])
        val_ids.append(int(v))
        fj = T_FACT_POSS.format(name=TRAIN_NAMES[n_i], obj=TRAIN_OBJECTS[o_i],
                                gold=PLACE_POOL[v])
        facts.append(fj)
        seg.append(_enc(fj))
    text = " ".join(facts)
    assert text == " ".join(facts)
    a = _enc(text)
    q = _enc(T_QUERY_POSS.format(name=pairs_l[t][0], obj=pairs_l[t][1]))
    co = [int(mul["cand"][i, j]) for j in range(4)]
    coll = [j for j in range(4) if PLACE_POOL[co[j]] in set(vals) and co[j] != int(mul["golds"][i, t])]
    tasks.append({"slot": 2, "slot_name": SLOT_MULTI, "kind": SLOT_MULTI, "w_ids": a,
                  "q_ids": q, "seg_ids": [list(x) for x in seg],
                  "cand_ids": [int(pid[x]) for x in co], "answer": int(mul["ans"][i]),
                  "cand_words": [PLACE_POOL[x] for x in co],
                  "collision_idxs": coll,
                  "meta": {"template": "possessive", "K": kf, "gap": 0, "target": t,
                           "slot2_kind": kind_name, "pairs": pairs_l, "values": val_ids}})
    # slot 3 varied
    vi = int(var["var_i"][i])
    fact_fmt, query_fmt = TRAIN_VARIED[vi]
    name, obj = TRAIN_NAMES[int(var["name"][i])], TRAIN_OBJECTS[int(var["obj"][i])]
    gi = int(var["gold"][i])
    a = _enc(fact_fmt.format(name=name, obj=obj, gold=PLACE_POOL[gi]))
    q = _enc(query_fmt.format(name=name, obj=obj))
    co = [int(var["cand"][i, j]) for j in range(4)]
    tasks.append({"slot": 3, "slot_name": SLOT_VARIED, "kind": SLOT_VARIED, "w_ids": a,
                  "q_ids": q, "seg_ids": [list(a)],
                  "cand_ids": [int(pid[x]) for x in co],
                  "answer": int(var["ans"][i]), "cand_words": [PLACE_POOL[x] for x in co],
                  "collision_idxs": [], "meta": {"template": f"varied{vi}", "K": 1, "gap": 0}})
    # slot 4 gap
    g = int(gap["gap"][i])
    name, obj = TRAIN_NAMES[int(gap["name"][i])], TRAIN_OBJECTS[int(gap["obj"][i])]
    gi = int(gap["gold"][i])
    a = _enc(T_FACT_POSS.format(name=name, obj=obj, gold=PLACE_POOL[gi]))
    if mm is None:
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    off = int(gap["wf_off"][i])
    w = [int(x) for x in np.asarray(mm[off:off + TRAIN_GAP_WINDOW], dtype=np.int64)]
    w_ids = a + w[:g]
    q = _enc(T_QUERY_POSS.format(name=name, obj=obj))
    co = [int(gap["cand"][i, j]) for j in range(4)]
    tasks.append({"slot": 4, "slot_name": SLOT_GAP, "kind": SLOT_GAP, "w_ids": w_ids,
                  "q_ids": q, "seg_ids": [list(w_ids)],
                  "cand_ids": [int(pid[x]) for x in co], "answer": int(gap["ans"][i]),
                  "cand_words": [PLACE_POOL[x] for x in co], "collision_idxs": [],
                  "meta": {"template": "possessive", "K": 1, "gap": g}})
    return tasks


def plan_stream_for_step(plan: dict, step: int, mm=None):
    """Full audit stream per slot: list of (full_ids, a_model_ids, b_ids, q_ids).

    slots 0..3: full = A + 256-token train filler + Q ; slot 4: full = A + 704-token gap window + Q.
    """
    i = int(step) % int(plan["steps"])
    if mm is None:
        mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    tasks = e12_tasks_for_step(plan, step, mm=mm)
    out = []
    for t, slot in zip(tasks, TRAIN_SLOT_NAMES):
        if slot == SLOT_GAP:
            off = int(plan["gap"]["wf_off"][i])
            w704 = [int(x) for x in np.asarray(mm[off:off + TRAIN_GAP_WINDOW], dtype=np.int64)]
            a = t["w_ids"][:len(t["w_ids"]) - int(plan["gap"]["gap"][i])]
            full = t["w_ids"] + w704[int(plan["gap"]["gap"][i]):] + t["q_ids"]
            out.append((full, a, w704, t["q_ids"]))
        else:
            off = int(plan[{"syn_poss": "syn", "nat": "nat", "multi": "mul",
                            "varied": "var"}[slot]]["b_off"][i])
            b = [int(x) for x in np.asarray(mm[off:off + EARLY_GAP], dtype=np.int64)]
            out.append((t["w_ids"] + b + t["q_ids"], t["w_ids"], b, t["q_ids"]))
    return out


# ===================================================================== frozen E11 eval suites (READ-ONLY)
def attach_seg_ids(tasks, suite=None):
    """Attach `seg_ids` (per-fact token encodings) to each task.

    Multi-fact / distractor tasks (meta pairs + values, len >= 2) are split into their exact
    fact sentences (T_FACT_POSS), each independently BPE-encoded with the frozen bpe_8k and
    verified against the stored notes_text.  Single-fact tasks get seg_ids = [w_ids] (E11
    pooled write).  The canonical E11 w_ids are never modified.
    """
    out = []
    for t in tasks:
        t = dict(t)
        meta = t.get("meta") or {}
        pairs = meta.get("pairs") or []
        values = meta.get("values") or []
        if len(pairs) >= 2 and len(pairs) == len(values):
            facts = [T_FACT_POSS.format(name=nm, obj=ob, gold=PLACE_POOL[int(v)])
                     for (nm, ob), v in zip(pairs, values)]
            joined = " ".join(facts)
            if t.get("notes_text") is not None and joined != t["notes_text"]:
                raise RuntimeError(f"E11 suite fact reconstruction mismatch for {t.get('id')}")
            seg = [_enc(f) for f in facts]
        else:
            seg = [list(t["w_ids"])]
        t["seg_ids"] = [list(x) for x in seg]
        out.append(t)
    return out


def load_e12_suite(suite: str):
    p = SUITE_FILE[suite]
    if not p.exists():
        raise FileNotFoundError(f"missing frozen E11 suite {p} (read-only parent; run E11 "
                                f"build-plan or unpack the E11 bundle)")
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return attach_seg_ids(rows, suite)


def load_anchor_tasks():
    """Frozen E10b/E10 test suite (600) converted to the E11 task dict format (read-only)."""
    vm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    tasks = []
    for t in e10.load_suite("test"):
        off = int(t["filler_off"])
        b_ids = [int(x) for x in np.asarray(vm[off:off + EARLY_GAP], dtype=np.int64)]
        tpl = "for" if t["kind"] == "synthetic" else "nat_query"
        tasks.append({"id": t["id"], "suite": SUITE_ANCHOR, "kind": t["kind"],
                      "cluster": str(t["cluster"]), "book": str(t["cluster"]), "template": tpl,
                      "K": 1, "gap": 0, "w_ids": [int(x) for x in t["a_ids"]],
                      "q_ids": [int(x) for x in t["q_ids"]], "b_ids": b_ids,
                      "cand_ids": [int(x) for x in t["cand_ids"]], "cand_words": t["cand_words"],
                      "answer": int(t["answer"]), "gold": t["gold"], "gold_i": int(t["gold_i"]),
                      "notes_text": t["fact_text"], "query_text": t["query_text"],
                      "collision_idxs": [], "stale_w_ids": None,
                      "meta": {"e10_kind": t["kind"], "filler_off": off},
                      "seg_ids": [[int(x) for x in t["a_ids"]]]})
    return tasks


_ALL_SUITE_CACHE = {}


def all_eval_suites():
    if not _ALL_SUITE_CACHE:
        _ALL_SUITE_CACHE[SUITE_ANCHOR] = load_anchor_tasks()
        for s in SUITES_E11:
            _ALL_SUITE_CACHE[s] = load_e12_suite(s)
    return _ALL_SUITE_CACHE


def suite_stats(tasks: list) -> dict:
    """Structural stats: counts, kinds, length ranges, writer span, candidate/entity checks."""
    n = len(tasks)
    kinds = {}
    for t in tasks:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    wl = [len(t["w_ids"]) for t in tasks]
    ql = [len(t["q_ids"]) for t in tasks]
    bad = 0
    for t in tasks:
        cs = set(int(c) for c in t["cand_ids"])
        if len(cs) != 4:
            bad += 1
        if int(t["cand_ids"][t["answer"]]) != int(t["cand_ids"][t["answer"]]):
            bad += 1
        if int(t["cand_ids"][t["answer"]]) not in cs:
            bad += 1
        if t["cand_words"][t["answer"]] != t["gold"]:
            bad += 1
        if len(t["w_ids"]) > WRITER_SPAN or len(t["q_ids"]) > CTX:
            bad += 1
        if t.get("b_ids") and any(int(x) in cs for x in t["b_ids"]):
            bad += 1
    return {"n": n, "by_kind": kinds, "writer_len_min": int(min(wl)), "writer_len_max": int(max(wl)),
            "q_len_min": int(min(ql)), "q_len_max": int(max(ql)), "structural_bad": int(bad),
            "templates": sorted({str(t["template"]) for t in tasks})}


def build_plan_cmd(args=None):
    """Build the frozen E12 train plan ONLY (evaluation suites = frozen E11 suites, read-only)."""
    steps = int(getattr(args, "steps", 0) or PLAN_STEPS)
    out_dir = Path(getattr(args, "out_dir", "") or ART)
    t0 = time.time()
    tokenizer()
    plan = build_e12_plan(steps, verbose=True)
    manifest = {
        "schema": "plastic_8k_2l_e12_plan_v1", "created_utc": now_utc(), "card_e12": CARD,
        "parent_e11_card": PARENT_E11_CARD,
        "seed_model": SEED, "seed_data": DATA_SEED, "seed_plan": PLAN_SEED, "seed_suite": SUITE_SEED,
        "train_steps": steps, "tasks_per_step": N_FACT_SLOTS,
        "slot_definition": list(TRAIN_SLOT_NAMES),
        "train_mix": {
            "slot_0_syn_poss": "single synthetic possessive (E10b template), TRAIN names/objects",
            "slot_1_nat": "E10b natural early-fact sentence from the frozen train stream",
            "slot_2_multi": "kind = s % 5: multi_k2 / multi_k4 / multi_k8 (k simultaneous "
                            "possessive facts, distinct (name,obj) pairs and distinct places, "
                            "random target) / distract_entity (2 facts same TRAIN name, "
                            "different objects) / distract_object (2 facts same TRAIN object, "
                            "different names)",
            "slot_3_varied": "single synthetic with one of 4 training-only varied (fact,query) "
                             "templates (var_i = step % 4)",
            "slot_4_gap": "single synthetic possessive, writer input A + g filler tokens, "
                          "g in {64,192,448} = TRAIN_GAPS[step % 3] (704-token window)",
        },
        "slot2_kinds": list(SLOT2_KINDS), "multi_train_k": list(MULTI_TRAIN_K),
        "templates": {"T_FACT_POSS": T_FACT_POSS, "T_QUERY_POSS": T_QUERY_POSS,
                      "TRAIN_VARIED": [list(x) for x in TRAIN_VARIED],
                      "HELDOUT_QUERY": list(HELDOUT_QUERY), "NAT_QUERY": NAT_QUERY},
        "writer_span": WRITER_SPAN, "early_gap_tokens": EARLY_GAP,
        "cluster_span": CLUSTER_SPAN, "place_pool": PLACE_POOL,
        "train_names": TRAIN_NAMES, "test_names": TEST_NAMES,
        "train_objects": TRAIN_OBJECTS, "test_objects": TEST_OBJECTS,
        "eval_suites_source": "frozen E11 suites (read-only, runs/plastic_8k_2l_e11/e11_suite_*.jsonl)",
        "eval_suite_sha256": {s: sha_or_none(SUITE_FILE[s]) for s in SUITES_E11},
        "eval_suite_pinned_sha256": dict(SUITE_SHA256),
        "eval_suites_n": {s: SUITE_N[s] for s in SUITES_E11},
        "train_plan_sha256": None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if out_dir != ART:
        out_dir.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for pre in ("syn", "nat", "mul", "var", "gap"):
            for k, v in plan[pre].items():
                arrays[f"{pre}_{k}"] = v
        arrays["steps"] = np.asarray([plan["steps"]], dtype=np.int64)
        np.savez_compressed(out_dir / "e12_plan_train.npz", **arrays)
        (out_dir / "plan_meta.json").write_text(json.dumps(_jsonable(manifest), indent=1),
                                                encoding="utf-8")
        print(f"[e12-plan] wrote probe plan to {out_dir}", flush=True)
        return manifest
    save_e12_plan(plan, manifest)
    manifest["train_plan_sha256"] = sha_or_none(PLAN_NPZ)
    (ART / "plan_meta.json").write_text(json.dumps(_jsonable(manifest), indent=1),
                                        encoding="utf-8")
    print(f"[e12-plan] plan {PLAN_NPZ} sha {manifest['train_plan_sha256']}", flush=True)
    for s in SUITES_E11:
        print(f"[e12-plan] frozen E11 suite {s} sha {sha_or_none(SUITE_FILE[s])} "
              f"(pinned {SUITE_SHA256[s]})", flush=True)
    return manifest


# ===================================================================== interface / specs
init_digest = e10c.init_digest
_pad_q = e10c._pad_q
_a_embeddings = e10c._a_embeddings
plain_query_logits = e10c.plain_query_logits


class MemPosKTwoLLM(m2.TwoLLM):
    """2L/8k backbone + dedicated learned memory-position embedding mem_pos [k_tokens, d].

    Used for the widened K=16 pooled control (e12-cond-mem-k16).  Backbone init stream is
    bitwise identical to ``m2.TwoLLM`` (super().__init__ runs the exact parent init; mem_pos
    is created AFTER it, N(0, 0.02^2)).  mem_pos is used ONLY for memory tokens
    (forward_with_memory_k); the plain path never touches it.
    """

    def __init__(self, cfg, k_tokens):
        super().__init__(cfg)
        d = int(cfg["d_model"])
        self.mem_pos = nn.Parameter(torch.empty(int(k_tokens), d))
        nn.init.normal_(self.mem_pos, mean=0.0, std=MEM_POS_INIT_STD)


def interface_spec() -> dict:
    spec = e10c.interface_spec()
    spec["e12_note"] = (
        "E12 is an isolated add-on over the read-only E11/E10c/E10b parents.  The 2L/8k "
        "skeleton, dedicated learned memory positions, attention-read K-token memory bank, "
        "conditional query-gated routing (memory ONLY on the retrieval-query path; plain NTP "
        "and plain standard ruler eval) and the frozen E11 evaluation suites are unchanged. "
        "E12 changes ONLY the write rule for multi-fact writer inputs and the training mix "
        "(slot 2 = multi K=2/4/8 + same-entity/same-object distractors).")
    spec["e12_slot_writer"] = {
        "arms": [PRIMARY, SHUFFLED],
        "segment_definition": (
            "explicit fact boundaries known from the task construction (train plan / frozen "
            "E11 suite meta pairs+values): multi-fact / distractor writer inputs are split "
            "into their exact fact sentences T_FACT_POSS, each independently BPE-encoded with "
            "the frozen bpe_8k (seg_ids, m = K fact segments); single-fact writer inputs "
            "(syn_poss/nat/varied/gap/anchor/axis1/axis3_gap/axis4/K=1) are ONE segment "
            "equal to the canonical E11 w_ids"),
        "single_fact_rule": "m == 1 -> E11 pooled write UNCHANGED: mem = MemoryTokenBank.write("
                            "tok_emb(w_ids).detach()) -> K=8 memory tokens (bitwise E11 path)",
        "multi_fact_rule": (
            "m >= 2 -> slot-resolved write: for each fact j in 0..m-1 call the same frozen "
            "bank on the detached fact-sentence embeddings and take the j-th output token "
            "(bank.write(emb(seg_j))[:, j, :]) as memory slot j; slots j >= m are exact zero "
            "vectors (absent facts); m <= K=8 asserted.  No extra parameters: the bank's "
            "output-token slices (token_gain[j], token_bias[j], up rows of token j) act as "
            "per-slot token parameters; slot-0..7 slices are all trained by the single-fact "
            "pooled write and by slot-resolved multi writes."),
        "reader": "unchanged: memory slot j enters as x_mem[j] = mem[j] + mem_pos[j] at the "
                  "dedicated learned memory positions; the query chunk keeps its exact plain "
                  "positions; the LM's own causal self-attention reads all K slots (no "
                  "additive residual path, no readout head, no logits bias)",
        "content_addressing": "the query (name + object) attends over all K slots; every "
                              "training task has a random target slot, so slot position is "
                              "uncorrelated with the answer and the read must be content-addressed",
        "shuffled_control": "e12-slot-mem-shuffled: same slot-resolved rule, memory written "
                            "from the NEXT example (fact-batch roll by 1 in training; next "
                            "task at eval)",
    }
    spec["e12_wide_writer"] = {
        "arm": WIDE,
        "rule": "widen the E11 pooled writer bank to K=16 memory tokens with mem_pos [16,384]: "
                "MemoryTokenBank(384, n_tokens=16, rank=64, max_pos=64) (430,592 params) + "
                "mem_pos (6,144 params); the whole writer input is pooled into 16 memory "
                "tokens (NO fact segmentation); same conditional routing",
        "params": {"total": WIDE_TOTAL_PARAMS, "added": WIDE_ADDED_PARAMS,
                   "bank": WIDE_BANK_ADDED_PARAMS, "mem_pos": WIDE_MEM_POS_PARAMS},
        "param_delta_vs_k8_arms": int(WIDE_TOTAL_PARAMS - TOTAL_PARAMS),
        "param_ratio_vs_k8_arms": round(WIDE_TOTAL_PARAMS / TOTAL_PARAMS, 5),
    }
    spec["e12_conditional_routing"] = (
        "all cond arms: memory tokens prepended ONLY on the retrieval-query path (any E12 "
        "suite / anchor task); ordinary NTP windows and the standard frozen-ruler language "
        "evaluation run the PLAIN LM path with no memory tokens.  CE_ntp is bitwise identical "
        "to the E10 plain step CE_ntp on the same weights/windows (audited).")
    return spec


def efficiency_spec() -> dict:
    base = m2.flops_per_token("2l-p0", T=CTX)["total"]
    per_pos = base / CTX
    rank = BANK_RANK
    writer_one = 2 * (2 * 60 * D_MODEL + 2 * D_MODEL * rank + 2 * rank * K_TOKENS * D_MODEL)
    # slot arms: 4 single-fact slots (1 bank write each) + slot 2 average segments
    # (k2/k4/k8/distract/distract -> (2+4+8+2+2)/5 = 3.6 bank writes on average)
    seg_avg_slot2 = float(np.mean([2, 4, 8, 2, 2]))
    writer_slot_step = (4 * writer_one) + seg_avg_slot2 * writer_one
    writer_wide_one = 2 * (2 * 60 * D_MODEL + 2 * D_MODEL * rank
                           + 2 * rank * K_TOKENS_WIDE * D_MODEL)
    writer_wide_step = N_FACT_SLOTS * writer_wide_one
    return {
        "bank_added_params": BANK_ADDED_PARAMS, "mem_pos_added_params": MEM_POS_PARAMS,
        "added_params_total": ADDED_PARAMS, "e12_total_params_k8_arms": TOTAL_PARAMS,
        "wide_bank_added_params": WIDE_BANK_ADDED_PARAMS,
        "wide_mem_pos_added_params": WIDE_MEM_POS_PARAMS,
        "wide_added_params_total": WIDE_ADDED_PARAMS,
        "e12_total_params_wide": WIDE_TOTAL_PARAMS,
        "plain_total_params": PLAIN_PARAMS, "e10_param_plain_total_params": 7014144,
        "e10_param_plain_vs_e12_k8_delta": int(7014144 - TOTAL_PARAMS),
        "base_flops_per_token_T256": int(base),
        "flops_per_token_position": round(per_pos, 1),
        "fact_slots_per_step": N_FACT_SLOTS,
        "writer_flops_per_bank_write": int(writer_one),
        "slot_arm_writer_flops_per_step": int(round(writer_slot_step)),
        "wide_writer_flops_per_step": int(writer_wide_step),
        "memory_token_forward_flops_per_step": int(N_FACT_SLOTS * K_TOKENS * per_pos),
        "wide_memory_token_forward_flops_per_step": int(N_FACT_SLOTS * K_TOKENS_WIDE * per_pos),
        "slot_arm_added_flops_per_nominal_token": round(
            (writer_slot_step + N_FACT_SLOTS * K_TOKENS * per_pos) / TOKENS_PER_STEP, 1),
        "wide_added_flops_per_nominal_token": round(
            (writer_wide_step + N_FACT_SLOTS * K_TOKENS_WIDE * per_pos) / TOKENS_PER_STEP, 1),
        "ntp_forward_tokens_per_step": int(NTP_TOKENS_PER_STEP),
        "note": ("analytic matmul FLOPs (2 x MACs).  Slot arms: up to m bank writes per "
                 "multi-fact task (slot 2 mean 3.6 segments/step); single-fact slots 1 bank "
                 "write each; K=8 memory positions on the 5 queries only.  Wide arm: 5 full "
                 "K=16 bank writes + K=16 memory positions on the 5 queries.  NTP and ruler "
                 "language forwards are plain for every arm.  Nominal budget unit remains "
                 "4,096 tokens/step (2,048 NTP targets + 5 fact tasks)."),
    }


def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown E12 arm {arm}")
    spec = ARM_SPECS[arm]
    if tiny:
        cfg = dict(m2.TINY_CFG_2L)
    else:
        cfg = {"name": "plastic_8k_2l_e12", "vocab_size": VOCAB, "d_model": D_MODEL,
               "n_layers": N_LAYERS, "n_heads": N_HEADS, "d_ff": int(spec["d_ff"]),
               "ctx": CTX, "dropout": 0.0, "plastic_heads": m2.PLASTIC_H,
               "plastic_dk": m2.DK, "plastic_dv": m2.DV, "plastic_kwta": m2.KWTA}
    cfg.update({"layout_2l": m2.LAYOUT_PLAIN, "plastic_kind": "none", "plastic_layers": [],
                "replace_blocks": [], "arm": arm, "card_e12": CARD, "seed": int(seed),
                "mem_kind": spec["kind"], "mem_mode": spec["mode"], "write_rule": spec["write"],
                "ntp_memory": False, "k_tokens": int(spec["k_tokens"]),
                "mem_pos": bool(spec["kind"] == "cond"),
                "turns_note": "plain 2L/8k skeleton (+ E12 slot-resolved / E11 pooled attention-"
                              "read memory interface for the cond arms; none for e12-plain)"})
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    """Build (model, bank, cfg). Cond arms: MemPosTwoLLM (imported read-only from E10c; K=8)
    or MemPosKTwoLLM (K=16 wide) + MemoryTokenBank; both cond arms with the same k share an
    identical init stream. Plain arm: m2.TwoLLM (no bank, no mem_pos). The backbone init
    stream is identical across all 4 arms."""
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    kind = ARM_SPECS[arm]["kind"]
    k = int(ARM_SPECS[arm]["k_tokens"])
    if kind == "plain":
        model = m2.TwoLLM(cfg)
        bank = None
    else:
        if k == K_TOKENS:
            model = e10c.MemPosTwoLLM(cfg)
        else:
            model = MemPosKTwoLLM(cfg, k)
        bank = MemoryTokenBank(int(cfg["d_model"]), n_tokens=k, rank=BANK_RANK,
                               max_pos=BANK_MAX_POS)
    if device is not None:
        model = model.to(device)
        if bank is not None:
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
    if spec["kind"] == "plain":
        return {"total": emb + attn + mlp, "added_vs_plain": 0, "embedding": emb,
                "attention": attn, "mlp": mlp, "bank": 0, "mem_pos": 0, "n_attn_layers": L,
                "d_ff": d_ff, "layout": "plain_2l_e12", "k_tokens": 0, "bank_rank": 0}
    k = int(spec["k_tokens"])
    bank = (d + BANK_MAX_POS + (d * BANK_RANK + BANK_RANK)
            + BANK_RANK * k * d + 2 * k * d)
    mem_pos = k * d
    return {"total": emb + attn + mlp + bank + mem_pos, "added_vs_plain": int(bank + mem_pos),
            "embedding": emb, "attention": attn, "mlp": mlp, "bank": bank, "mem_pos": mem_pos,
            "n_attn_layers": L, "d_ff": d_ff, "layout": "plain_2l_e12", "k_tokens": k,
            "bank_rank": BANK_RANK}


def flops_per_token(arm: str, T: int = CTX) -> dict:
    spec = ARM_SPECS[arm]
    base = e10._base_flops(int(spec["d_ff"]), T=T)
    out = dict(base)
    eff = efficiency_spec()
    if spec["kind"] == "plain":
        out["memory_interface"] = 0
    elif spec["write"] == "slot":
        out["memory_interface"] = int(round(eff["slot_arm_added_flops_per_nominal_token"]))
    else:
        out["memory_interface"] = int(round(eff["wide_added_flops_per_nominal_token"]))
    out["total"] = int(base["total"] + out["memory_interface"])
    out["arm"] = arm
    return out


def forward_with_memory_k(model, mem, q_ids, q_lens, want_attn=False):
    """Query forward with K memory tokens prepended at DEDICATED memory positions.

    Generic K (8 for the slot/shuffled arms, 16 for the wide control); for K=8 it is
    operation-for-operation identical to e10c.forward_with_memory (audited).  mem [B,K,d];
    q_ids [B,T] padded; q_lens [B].  Positions: memory token k uses the dedicated learned
    embedding mem_pos[k]; query tokens use pos_emb rows 0..T-1 (exact plain positions).
    """
    B, K, d = mem.shape
    T = int(q_ids.shape[1])
    dev = q_ids.device
    mp_ = getattr(model, "mem_pos", None)
    if mp_ is None or int(mp_.shape[0]) != int(K):
        raise ValueError(f"model mem_pos does not match K={K}")
    if T > CTX:
        raise ValueError(f"query length {T} exceeds ctx {CTX}")
    mem_in = mem + mp_.unsqueeze(0).to(dtype=mem.dtype)
    pos_q = model.pos_emb(torch.arange(T, device=dev))
    q_in = model.tok_emb(q_ids) + pos_q.unsqueeze(0)
    x = torch.cat([mem_in, q_in], dim=1)
    x = model.drop(x)
    stats = []
    q_lens = q_lens.to(dev).long()
    for blk in model.blocks:
        if want_attn:
            x, p = e10.block_with_attn(blk, x)
            last = K + q_lens - 1
            ar = torch.arange(B, device=dev)
            m_last = p[ar, :, last, :K].sum(-1).mean(dim=1)
            m_qmean = torch.zeros(B, device=dev)
            for i in range(B):
                Lq = int(q_lens[i])
                m_qmean[i] = p[i, :, K:K + Lq, :K].sum(-1).mean()
            stats.append({"last": m_last.detach(), "qmean": m_qmean.detach()})
        else:
            x = blk(x)
    logits = model.head(model.ln_f(x))
    return (logits, stats) if want_attn else logits


def write_memory_pooled(model, bank, ids_list):
    """E11 pooled write: mem [B,K,d] written from each row's (detached) writer input ids."""
    A, M = _a_embeddings(model, ids_list)
    return bank.write(A, mask=M)


def write_memory_slot(model, bank, seg_lists):
    """Slot-resolved write: mem [B,K,d], K=8.

    Row with m == 1 segment: E11 pooled write unchanged (bank.write of the whole segment).
    Row with m >= 2 fact segments: slot j = bank.write(emb(seg_j))[:, j, :] for j < m;
    slots j >= m are exact zero vectors.  m <= K asserted.
    """
    B = len(seg_lists)
    K = int(getattr(bank, "n_tokens", 0))
    if K != K_TOKENS:
        raise ValueError(f"slot writer requires K={K_TOKENS}, bank has {K}")
    if any(len(s) < 1 or len(s) > K for s in seg_lists):
        raise ValueError("seg_lists rows must have 1..K segments")
    d = int(model.cfg["d_model"])
    dev = next(model.parameters()).device
    out = torch.zeros(B, K, d, device=dev, dtype=torch.float32)
    m1 = [i for i, s in enumerate(seg_lists) if len(s) == 1]
    if m1:
        w = bank.write(*_a_embeddings(model, [seg_lists[i][0] for i in m1]))
        out[m1] = w.float()
    mm_idx = [i for i, s in enumerate(seg_lists) if len(s) > 1]
    for j in range(K):
        rows = [i for i in mm_idx if len(seg_lists[i]) > j]
        if not rows:
            continue
        w = bank.write(*_a_embeddings(model, [seg_lists[i][j] for i in rows]))
        out[rows, j, :] = w[:, j, :].float()
    return out


def write_memory_arm(model, bank, arm, seg_lists, w_ids_list=None):
    """Arm-specific writer: slot-resolved (K=8 slot arms) or pooled (K=8 / K=16)."""
    write_rule = ARM_SPECS[arm]["write"]
    if write_rule == "slot":
        return write_memory_slot(model, bank, seg_lists)
    if write_rule == "pooled":
        if w_ids_list is None:
            raise ValueError("pooled writer requires w_ids_list")
        return write_memory_pooled(model, bank, w_ids_list)
    raise ValueError(f"arm {arm} has no memory writer")


# ===================================================================== training step
def e12_step_loss(model, bank, mm, win_row, book_start, tasks, device, arm,
                  step: int = 0, lam_fact: float = LAM_FACT, lam_ntp: float = 1.0,
                  want_diag: bool = False):
    """One E12 optimisation step -> (loss, info).

    loss = lam_ntp * CE_ntp + lam_fact * mean_{5 slots} CE_fact(slot)
      CE_ntp: 8 frozen 256-token windows (2,048 targets), PLAIN forward for ALL 4 arms.
      CE_fact: the 5 frozen E12 fact tasks of the step (syn_poss, nat, multi/distract,
               varied, gap); 4-way candidate CE at the last query token.  Cond arms:
               memory written from the task's writer input at the dedicated memory
               positions (slot arms: slot-resolved for multi-fact segments, E11 pooled for
               single-segment inputs; wide arm: K=16 pooled); shuffled slot arm writes from
               the next slot's task (roll by 1); e12-plain uses plain query logits.
    """
    spec = ARM_SPECS[arm]
    is_plain = (spec["kind"] == "plain")
    shuffled = (spec["mode"] == "shuffled")
    info = {}
    n_expected = N_FACT_SLOTS
    if len(tasks) != n_expected:
        raise ValueError(f"expected {n_expected} E12 fact slots, got {len(tasks)}")
    # ---------------- NTP: 8 frozen windows (plain forward)
    offs = [int(win_row[j][0]) for j in range(NTP_SLOTS)]
    xs = np.stack([np.asarray(mm[o:o + CTX], dtype=np.int64) for o in offs])
    ys = np.stack([np.asarray(mm[o + 1:o + CTX + 1], dtype=np.int64) for o in offs])
    x = torch.from_numpy(xs).to(device)
    y = torch.from_numpy(ys).to(device)
    logits_ntp, _h, _st, _ls = model.forward_chunk(x, state=None)
    ce_ntp = F.cross_entropy(logits_ntp.float().reshape(-1, VOCAB), y.reshape(-1))
    info["ce_ntp"] = float(ce_ntp.detach())
    info["ntp_memory_applied"] = 0
    info["mem_ntp_norm"] = 0.0

    # ---------------- 5 E12 fact slots
    w_list = [t["w_ids"] for t in tasks]
    q_list = [t["q_ids"] for t in tasks]
    seg_list = [t["seg_ids"] for t in tasks]
    cands = torch.tensor([t["cand_ids"] for t in tasks], dtype=torch.long, device=device)
    ans = torch.tensor([t["answer"] for t in tasks], dtype=torch.long, device=device)
    Q, q_lens = _pad_q(q_list, device)
    ar = torch.arange(n_expected, device=device)
    mem = None
    st_f = None
    if is_plain:
        ql = plain_query_logits(model, Q, q_lens)
    else:
        if shuffled:
            w_use = w_list[1:] + w_list[:1]
            seg_use = seg_list[1:] + seg_list[:1]
        else:
            w_use = w_list
            seg_use = seg_list
        mem = write_memory_arm(model, bank, arm, seg_use, w_use)      # [5,K,d]
        K = int(mem.shape[1])
        if want_diag:
            lg_f, st_f = forward_with_memory_k(model, mem, Q, q_lens, want_attn=True)
        else:
            lg_f = forward_with_memory_k(model, mem, Q, q_lens, want_attn=False)
        ql = lg_f[ar, K + q_lens - 1]
    cl = ql.gather(1, cands)
    ce_each = F.cross_entropy(cl.float(), ans, reduction="none")
    ce_fact = ce_each.mean()
    info["ce_fact"] = float(ce_fact.detach())
    for j, t in enumerate(tasks):
        info[f"ce_fact_slot{j}_{t.get('slot_name', '?')}"] = float(ce_each[j].detach())
    loss = lam_ntp * ce_ntp + lam_fact * ce_fact
    info["loss"] = float(loss.detach())

    if want_diag and mem is not None:
        md = mem.detach().float()
        K = int(md.shape[1])
        norms = md.pow(2).sum(-1).sqrt()
        info["mem_norm"] = float(norms.mean())
        info["mem_norm_max"] = float(norms.max())
        unit = md / norms.unsqueeze(-1).clamp_min(1e-8)
        cos = unit @ unit.transpose(1, 2)
        off = ~torch.eye(K, dtype=torch.bool, device=device)
        info["mem_pair_cos"] = float(cos[:, off].mean())
        info["mem_task_diff"] = float((md[:-1] - md[1:]).norm(dim=-1).mean())
        for li, s in enumerate(st_f or []):
            info[f"attn_mass_mem_last_L{li}"] = float(s["last"].mean())
            info[f"attn_mass_mem_qmean_L{li}"] = float(s["qmean"].mean())
    elif want_diag:
        info.update({"mem_norm": 0.0, "mem_norm_max": 0.0, "mem_pair_cos": 0.0,
                     "mem_task_diff": 0.0, "attn_mass_mem_last_L0": 0.0,
                     "attn_mass_mem_last_L1": 0.0, "attn_mass_mem_qmean_L0": 0.0,
                     "attn_mass_mem_qmean_L1": 0.0})
    return loss, info


def save_ckpt_e11(path, model, bank, opt, state, cfg):
    ck = {"config": cfg, "model": model.state_dict(),
          "bank": (bank.state_dict() if bank is not None else None),
          "bank_config": ({"class": "memory_tokens.MemoryTokenBank", "d_model": int(cfg["d_model"]),
                           "n_tokens": int(cfg.get("k_tokens", K_TOKENS)),
                           "rank": BANK_RANK, "max_pos": BANK_MAX_POS}
                          if bank is not None else None),
          "mem_pos": bool(cfg.get("mem_pos", False)),
          "opt": opt.state_dict() if opt is not None else None, "state": state,
          "saved": now_utc()}
    tmp = Path(str(path) + ".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


def load_model_from_ckpt(ckpt_path, device=None, eval_mode=True):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if cfg.get("mem_kind") == "cond":
        if not ck.get("mem_pos", False):
            raise RuntimeError(f"{ckpt_path}: cond checkpoint missing mem_pos")
        k = int(cfg.get("k_tokens", K_TOKENS))
        if k == K_TOKENS:
            model = e10c.MemPosTwoLLM(cfg)
        else:
            model = MemPosKTwoLLM(cfg, k)
    else:
        model = m2.TwoLLM(cfg)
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
    is_plain = (spec["kind"] == "plain")
    budget = args.budget or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    if budget == FULL:
        check_full_snapshot()
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else train_dir(budget, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(SEED)
    win = p8.load_windows()
    plan = load_e12_plan()
    boundaries = _read_json(p8.BOUNDARIES_PATH)["boundaries"]
    book_start = {int(b["book_id"]): int(b["tok_start"]) for b in boundaries}
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    model, bank, cfg = build_model(arm, tiny=bool(getattr(args, "tiny", False)), seed=SEED,
                                   device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    params = list(model.parameters()) + (list(bank.parameters()) if bank is not None else [])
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
             "n_params": n_params, "n_added_params": n_added, "card_e12": CARD,
             "kind": spec["kind"], "mode": spec["mode"], "lam_fact": LAM_FACT,
             "fact_slots_per_step": N_FACT_SLOTS, "from_scratch": True,
             "init": "random (seed_all(SEED) before model construction; bank created after the model)"}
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
        print(f"[e12-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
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
        "fact_slots_per_step": N_FACT_SLOTS, "train_slot_names": list(TRAIN_SLOT_NAMES),
        "from_scratch": True, "device": str(device), "started": now_utc()}), indent=1),
        encoding="utf-8")
    print(f"[e12-train] arm={arm} budget={budget} kind={spec['kind']} mode={spec['mode']} "
          f"params={n_params} added={n_added} steps={target_steps} warmup={warmup} device={device}",
          flush=True)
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
        tasks = e12_tasks_for_step(plan, s, mm=mm)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            loss, info = e12_step_loss(model, bank, mm, steps_data[s % len(steps_data)], book_start,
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
            print(f"[e12-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"loss={info['loss']:.4f} ntp={info['ce_ntp']:.4f} fact={info['ce_fact']:.4f} "
                  f"lr={lr:.2e} ({rec['elapsed_s']}s)", flush=True)
            del info
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            ev = p8.eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev,
                   "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(_jsonable(rec)) + "\n")
            print(f"[e12-val] {arm} step={state['step']} val_nll={ev['val_nll']:.4f} "
                  f"top1={ev['val_top1']:.4f}", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            save_ckpt_e11(ckpt_path, model, bank, opt, state, cfg)
            t0 = time.time()
            print(f"[e12-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    save_ckpt_e11(ckpt_path, model, bank, opt,
                  state if not state["completed"] else {**state, "opt_saved": False}, cfg)
    peak_mib = (float(torch.cuda.max_memory_allocated()) / 1048576.0) if device.type == "cuda" else None
    out = {
        "created_utc": now_utc(), "card_e12": CARD, "arm": arm, "budget": budget,
        "kind": spec["kind"], "mode": spec["mode"], "budget_spec": bspec, "config": cfg,
        "completed": bool(state["completed"]), "step": int(state["step"]),
        "target_steps": int(state["target_steps"]), "warmup": int(warmup),
        "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "peak_vram_mib": None if peak_mib is None else round(peak_mib, 1),
        "n_params": n_params, "n_added_params": n_added,
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "seed": SEED, "lam_fact": LAM_FACT, "fact_slots_per_step": N_FACT_SLOTS,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "from_scratch": True, "history": state["history"],
        "ckpt_sha256": sha_or_none(ckpt_path),
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN),
        "windows_sha256": sha_or_none(p8.WINDOWS_PATH),
        "plan_npz_sha256": sha_or_none(PLAN_NPZ),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    (out_dir / "train.json").write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[e12-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"peak_mb={out['peak_vram_mib']} wrote {out_dir / 'train.json'}", flush=True)
    del model, bank, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ===================================================================== val
def _val_mem_nll_arm(model, bank, arm, val_mm, starts, device, batch=8):
    """Diagnostic with-memory val NLL: memory from the preceding up-to-768 val.bin tokens at
    the dedicated memory positions (single segment -> pooled write; K=8 or K=16 bank)."""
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
                mem = write_memory_arm(model, bank, arm, [[p] for p in prevs], prevs)
                lg = forward_with_memory_k(model, mem, x,
                                           torch.full((len(ss),), CTX, dtype=torch.long,
                                                      device=device))
            K = int(mem.shape[1])
            lf = lg[:, K:K + CTX].float()
            nll += float(F.cross_entropy(lf.reshape(-1, lf.size(-1)), y.reshape(-1),
                                         reduction="sum"))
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
        print(f"[e12-val] exists, skipping {out_path}", flush=True)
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
    ev = p8.eval_val_nll(model, val_mm, starts, device)
    bpt = float(_read_json(p8.CORPUS_META).get("bytes_per_token", 3.705))
    spec = ARM_SPECS[arm]
    out = {"schema": "plastic_8k_2l_e12_val_v1", "created_utc": now_utc(), "card_e12": CARD,
           "arm": arm, "budget": budget, "kind": spec["kind"], "mode": spec["mode"],
           "lam_fact": LAM_FACT, "step": int(ck["state"].get("step", -1)),
           "checkpoint_sha256": sha_or_none(ckpt_path),
           "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
           "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
           "val_eval_batches": p8.VAL_EVAL_BATCHES, "val_batch": p8.VAL_BATCH, "val_ctx": CTX,
           "val_bin_sha256": sha_or_none(p8.VAL_BIN), "elapsed_s": round(time.time() - t0, 1),
           "evidence_label": EVIDENCE_LABEL[budget],
           "note": "val_nll = trunk-only plain single-chunk forward (memory off) on the fixed "
                   "960-window val grid for every arm (same convention as E8/E10/E10b/E10c)"}
    if bank is not None:
        mv = _val_mem_nll_arm(model, bank, arm, val_mm, starts, device)
        out.update({"val_nll_mem": round(mv["val_nll_mem"], 6),
                    "val_top1_mem": round(mv["val_top1_mem"], 5),
                    "val_bpb_mem": round(mv["val_nll_mem"] / math.log(2) / bpt, 5),
                    "note_mem": "diagnostic with-memory val NLL: memory from the preceding "
                                "up-to-768 val.bin tokens at the dedicated memory positions",
                    "elapsed_s": round(time.time() - t0, 1)})
    out_path.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[e12-val] {arm} [{budget}] val_nll={out['val_nll']:.5f} bpb={out['val_bpb']:.4f}"
          + (f" val_nll_mem={out['val_nll_mem']:.5f}" if "val_nll_mem" in out else "")
          + f" ({out['elapsed_s']}s)", flush=True)
    return out


# ===================================================================== frozen-ruler eval
def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def ruler_mode_for(arm: str, plug):
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown E11 arm {arm}")
    if plug is not None and plug not in RULER_PLUGS.get(arm, ()):
        raise ValueError(f"plug {plug} not registered for arm {arm}")
    if plug is not None:
        return RULER_PLUG_MODE[plug]
    return RULER_MODE_STD[arm]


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
        print(f"[e12-eval] exists, skipping {out_path}", flush=True)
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
    scorer = e10c.E10cRulerScorer(model, bank, device, mode=mode, use_amp=not bool(args.no_amp))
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
        print(f"[e12-eval] {arm}{'@' + plug if plug else ''} [{budget}] {fam}: "
              f"{fams[fam]['summary']} ({fams[fam]['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e12_eval_v1", "created_utc": now_utc(), "card_e12": CARD,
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
    print(f"[e12-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


# ===================================================================== E11 / anchor suite eval
def _suite_summary(rows) -> dict:
    n = len(rows)
    k = sum(int(r["correct"]) for r in rows)
    coll = sum(int(r.get("is_collision", 0)) for r in rows)
    errors = n - k
    by_kind = {}
    for kind in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == kind]
        kk = sum(int(r["correct"]) for r in rs)
        cc = sum(int(r.get("is_collision", 0)) for r in rs)
        by_kind[kind] = {"n": len(rs), "top1": round(kk / max(len(rs), 1), 4),
                         "collision_rate": round(cc / max(len(rs), 1), 4)}
    return {"n": n, "top1": round(k / max(n, 1), 4),
            "mean_nll_cand": round(float(np.mean([r["nll_cand"] for r in rows])), 5),
            "errors": int(errors), "collisions": int(coll),
            "collision_rate": round(coll / max(n, 1), 4),
            "collision_share_of_errors": (round(coll / errors, 4) if errors > 0 else None),
            "by_kind": by_kind}


@torch.inference_mode()
def _eval_suite(model, bank, tasks, mode, arm, device, amp=True):
    """Evaluate one suite in one mode -> dict(rows, summary, diagnostics)."""
    B = len(tasks)
    mem_mode = mode in ("memory", "learned", "shuffled_eval", "stale_eval")
    rows = []
    diag = {"attn_last_L0": [], "attn_last_L1": [], "attn_qmean_L0": [], "attn_qmean_L1": [],
            "mem_norm": [], "mem_pair_cos": [], "mem_consec_diff": []}
    bs = 32
    if mem_mode:
        if bank is None:
            raise RuntimeError("memory mode requires a bank")
        for i0 in range(0, B, bs):
            ts = tasks[i0:i0 + bs]
            n = len(ts)
            w_use = []
            seg_use = []
            stale_kinds = []
            for k, t in enumerate(ts):
                gi = i0 + k
                nxt = tasks[(gi + 1) % B]
                if mode == "memory":
                    w_use.append(t["w_ids"])
                    seg_use.append(t.get("seg_ids") or [t["w_ids"]])
                    stale_kinds.append("memory")
                elif mode in ("shuffled_eval",) or (mode == "learned" and arm == SHUFFLED):
                    w_use.append(nxt["w_ids"])
                    seg_use.append(nxt.get("seg_ids") or [nxt["w_ids"]])
                    stale_kinds.append("next_task")
                elif mode == "stale_eval":
                    if t.get("stale_w_ids") is not None:
                        w_use.append(t["stale_w_ids"])
                        seg_use.append([list(t["stale_w_ids"])])
                        stale_kinds.append("in_context_stale_fact")
                    else:
                        w_use.append(nxt["w_ids"])
                        seg_use.append(nxt.get("seg_ids") or [nxt["w_ids"]])
                        stale_kinds.append("next_task")
                else:
                    w_use.append(nxt["w_ids"])
                    seg_use.append(nxt.get("seg_ids") or [nxt["w_ids"]])
                    stale_kinds.append("next_task")
            Q, q_lens = _pad_q([t["q_ids"] for t in ts], device)
            cands = torch.tensor([t["cand_ids"] for t in ts], dtype=torch.long, device=device)
            ans = torch.tensor([t["answer"] for t in ts], dtype=torch.long, device=device)
            ar = torch.arange(n, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                mem = write_memory_arm(model, bank, arm, seg_use, w_use)
                lg, st = forward_with_memory_k(model, mem, Q, q_lens, want_attn=True)
            K = int(mem.shape[1])
            ql = lg[ar, K + q_lens - 1]
            md = mem.detach().float()
            norms = md.pow(2).sum(-1).sqrt()
            unit = md / norms.unsqueeze(-1).clamp_min(1e-8)
            cos = unit @ unit.transpose(1, 2)
            off_e = ~torch.eye(K, dtype=torch.bool, device=device)
            for k in range(n):
                diag["mem_norm"].append(float(norms[k].mean()))
                diag["mem_pair_cos"].append(float(cos[k][off_e].mean()))
                if k + 1 < n:
                    diag["mem_consec_diff"].append(float((md[k] - md[k + 1]).norm(dim=-1).mean()))
            for li, s in enumerate(st):
                diag[f"attn_last_L{li}"].extend([float(x) for x in s["last"]])
                diag[f"attn_qmean_L{li}"].extend([float(x) for x in s["qmean"]])
            cl = ql.gather(1, cands)
            pred, corr, nll = e10._cand_logits_stats(cl, ans)
            for k, t in enumerate(ts):
                ci = set(int(x) for x in t.get("collision_idxs", []))
                rows.append({"id": t["id"], "suite": t["suite"], "kind": t["kind"],
                             "cluster": str(t["cluster"]), "book": str(t["cluster"]),
                             "template": t.get("template"), "K": int(t.get("K", 1)),
                             "gap": int(t.get("gap", 0)),
                             "correct": int(corr[k]), "nll_cand": float(nll[k]),
                             "pred": int(pred[k]), "answer": int(t["answer"]),
                             "gold": t["gold"], "cand_words": t["cand_words"],
                             "collision_idxs": sorted(ci),
                             "is_collision": int(int(pred[k]) in ci),
                             "stale_kind": stale_kinds[k]})
    elif mode == "memoff":
        for i0 in range(0, B, bs):
            ts = tasks[i0:i0 + bs]
            n = len(ts)
            Q, q_lens = _pad_q([t["q_ids"] for t in ts], device)
            cands = torch.tensor([t["cand_ids"] for t in ts], dtype=torch.long, device=device)
            ans = torch.tensor([t["answer"] for t in ts], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                ql = plain_query_logits(model, Q, q_lens)
            cl = ql.gather(1, cands)
            pred, corr, nll = e10._cand_logits_stats(cl, ans)
            for k, t in enumerate(ts):
                ci = set(int(x) for x in t.get("collision_idxs", []))
                rows.append({"id": t["id"], "suite": t["suite"], "kind": t["kind"],
                             "cluster": str(t["cluster"]), "book": str(t["cluster"]),
                             "template": t.get("template"), "K": int(t.get("K", 1)),
                             "gap": int(t.get("gap", 0)), "correct": int(corr[k]),
                             "nll_cand": float(nll[k]), "pred": int(pred[k]),
                             "answer": int(t["answer"]), "gold": t["gold"],
                             "cand_words": t["cand_words"], "collision_idxs": sorted(ci),
                             "is_collision": int(int(pred[k]) in ci), "stale_kind": "memoff"})
    elif mode == "truncated":
        for i0 in range(0, B, bs):
            ts = tasks[i0:i0 + bs]
            n = len(ts)
            tails = []
            for t in ts:
                seq = (list(t["w_ids"]) + list(t["b_ids"]) + list(t["q_ids"]))[-CTX:]
                tails.append(seq)
            maxT = max(len(x) for x in tails)
            X = torch.zeros(n, maxT, dtype=torch.long, device=device)
            lens = torch.tensor([len(x) for x in tails], dtype=torch.long, device=device)
            for k, x in enumerate(tails):
                X[k, :len(x)] = torch.as_tensor(x, dtype=torch.long, device=device)
            cands = torch.tensor([t["cand_ids"] for t in ts], dtype=torch.long, device=device)
            ans = torch.tensor([t["answer"] for t in ts], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                ql = plain_query_logits(model, X, lens)
            cl = ql.gather(1, cands)
            pred, corr, nll = e10._cand_logits_stats(cl, ans)
            for k, t in enumerate(ts):
                ci = set(int(x) for x in t.get("collision_idxs", []))
                rows.append({"id": t["id"], "suite": t["suite"], "kind": t["kind"],
                             "cluster": str(t["cluster"]), "book": str(t["cluster"]),
                             "template": t.get("template"), "K": int(t.get("K", 1)),
                             "gap": int(t.get("gap", 0)), "correct": int(corr[k]),
                             "nll_cand": float(nll[k]), "pred": int(pred[k]),
                             "answer": int(t["answer"]), "gold": t["gold"],
                             "cand_words": t["cand_words"], "collision_idxs": sorted(ci),
                             "is_collision": int(int(pred[k]) in ci), "stale_kind": "truncated"})
    elif mode == "note":
        tok = tokenizer()
        for i0 in range(0, B, bs):
            ts = tasks[i0:i0 + bs]
            n = len(ts)
            prompts = []
            for t in ts:
                txt = NOTE_PREFIX + str(t["notes_text"]) + "\n" + str(t["query_text"])
                ids = _enc(txt)[-CTX:]
                prompts.append(ids if ids else [0])
            maxT = max(len(x) for x in prompts)
            X = torch.zeros(n, maxT, dtype=torch.long, device=device)
            lens = torch.tensor([len(x) for x in prompts], dtype=torch.long, device=device)
            for k, x in enumerate(prompts):
                X[k, :len(x)] = torch.as_tensor(x, dtype=torch.long, device=device)
            cands = torch.tensor([t["cand_ids"] for t in ts], dtype=torch.long, device=device)
            ans = torch.tensor([t["answer"] for t in ts], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                ql = plain_query_logits(model, X, lens)
            cl = ql.gather(1, cands)
            pred, corr, nll = e10._cand_logits_stats(cl, ans)
            for k, t in enumerate(ts):
                ci = set(int(x) for x in t.get("collision_idxs", []))
                rows.append({"id": t["id"], "suite": t["suite"], "kind": t["kind"],
                             "cluster": str(t["cluster"]), "book": str(t["cluster"]),
                             "template": t.get("template"), "K": int(t.get("K", 1)),
                             "gap": int(t.get("gap", 0)), "correct": int(corr[k]),
                             "nll_cand": float(nll[k]), "pred": int(pred[k]),
                             "answer": int(t["answer"]), "gold": t["gold"],
                             "cand_words": t["cand_words"], "collision_idxs": sorted(ci),
                             "is_collision": int(int(pred[k]) in ci), "stale_kind": "note"})
    else:
        raise ValueError(f"unknown fact eval mode {mode}")
    dsum = {}
    for k, v in diag.items():
        if v:
            dsum[k] = {"mean": round(float(np.mean(v)), 6), "n": int(len(v))}
    return {"rows": rows, "summary": _suite_summary(rows), "diagnostics": dsum}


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
        print(f"[e12-fact] all modes exist for {arm}, skipping", flush=True)
        return None
    model, bank, cfg, ck = load_model_from_ckpt(ckpt_path, device=device, eval_mode=True)
    suites = all_eval_suites()
    results = {}
    for mode in todo:
        t0 = time.time()
        out = {"schema": "plastic_8k_2l_e12_fact_eval_v1", "created_utc": now_utc(),
               "card_e12": CARD, "arm": arm, "budget": budget, "mode": mode,
               "mode_description": FACT_MODE_DESC[mode], "lam_fact": LAM_FACT,
               "checkpoint_sha256": sha_or_none(ckpt_path),
               "train_step": int(ck["state"].get("step", -1)),
               "params": int(model.num_params() + (bank.num_params() if bank is not None else 0)),
               "added_params": int(analytic_param_breakdown(arm)["added_vs_plain"]),
               "suites": {}, "evidence_label": EVIDENCE_LABEL[budget]}
        for suite in SUITES_EVAL:
            ev = _eval_suite(model, bank, suites[suite], mode, arm, device,
                             amp=not bool(args.no_amp))
            out["suites"][suite] = ev
            print(f"[e12-fact] {arm} [{budget}] {mode} {suite}: {ev['summary']['top1']} "
                  f"(n={ev['summary']['n']}) ({time.time() - t0:.1f}s)", flush=True)
        out["elapsed_s"] = round(time.time() - t0, 1)
        p = fd / f"fact_{arm}_{mode}.json"
        p.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
        print(f"[e12-fact] wrote {p}", flush=True)
        results[mode] = out
    return results

# ===================================================================== summarize helpers
def _fact_eval(budget, arm, mode):
    p = fact_dir(budget) / f"fact_{arm}_{mode}.json"
    if not p.exists():
        raise FileNotFoundError(f"missing E11 fact eval {p}")
    return _read_json(p)


def _rows(budget, arm, mode, suite):
    return _fact_eval(budget, arm, mode)["suites"][suite]["rows"]


def _filt(rows, subset):
    if not subset:
        return list(rows)
    return [r for r in rows if all(r.get(k) == v for k, v in subset.items())]


def _top1_pair(rows_a, rows_b):
    return sc.paired_primary_test(rows_a, rows_b, field="correct", cluster_key="book",
                                  n_boot=int(N_BOOT), seed=1234)


def _agg(rows):
    n = len(rows)
    k = sum(int(r["correct"]) for r in rows)
    coll = sum(int(r.get("is_collision", 0)) for r in rows)
    err = n - k
    return {"n": n, "k": int(k), "top1": round(k / max(n, 1), 4),
            "collision_rate": round(coll / max(n, 1), 4),
            "collision_share_of_errors": (round(coll / err, 4) if err > 0 else None),
            "mean_nll_cand": round(float(np.mean([r["nll_cand"] for r in rows])), 5) if rows else None}


MODE_LABELS = (
    (PRIMARY, "memory"), (PRIMARY, "memoff"), (PRIMARY, "shuffled_eval"), (PRIMARY, "stale_eval"),
    (SHUFFLED, "learned"), (SHUFFLED, "memoff"),
    (WIDE, "memory"), (WIDE, "memoff"), (WIDE, "shuffled_eval"), (WIDE, "stale_eval"),
    (PLAIN, "truncated"), (PLAIN, "note"),
)


def _mode_table(budget, suite, subset=None):
    out = {}
    for arm, mode in MODE_LABELS:
        try:
            rows = _filt(_rows(budget, arm, mode, suite), subset)
        except FileNotFoundError:
            continue
        a = _agg(rows)
        out[f"{arm}[{mode}]"] = {"n": a["n"], "top1": a["top1"],
                                 "collision_rate": a["collision_rate"],
                                 "mean_nll_cand": a["mean_nll_cand"]}
    return out


SUITE_COMPARE_DEFS = (
    ("vs_shuffled_arm", SHUFFLED, "learned",
     "slot-mem[memory] vs shuffled-memory conditional arm (memory-content control)"),
    ("vs_plain_truncated", PLAIN, "truncated",
     "slot-mem[memory] vs matched plain control e12-plain[truncated]"),
    ("vs_own_memoff", PRIMARY, "memoff",
     "slot-mem[memory] vs own memory-off plug (same-backbone memory readout effect)"),
    ("vs_plain_note", PLAIN, "note",
     "slot-mem[memory] vs matched plain control e12-plain[note] (external note prompt)"),
)
WIDE_COMPARE_DEFS = (
    ("vs_shuffled_next", WIDE, "shuffled_eval",
     "cond-mem-k16[memory] vs k16 next-task memory (memory-content control)"),
    ("vs_plain_truncated", PLAIN, "truncated",
     "cond-mem-k16[memory] vs matched plain control e12-plain[truncated]"),
    ("vs_own_memoff", WIDE, "memoff",
     "cond-mem-k16[memory] vs own memory-off plug (same-backbone memory readout effect)"),
    ("vs_plain_note", PLAIN, "note",
     "cond-mem-k16[memory] vs matched plain control e12-plain[note] (external note prompt)"),
)


def _suite_family(budget, suite, subset=None, threshold=None, label=None, a_arm=None,
                  a_mode="memory", compare=None):
    """Comparison family on a suite (or subset) vs the 4 pre-registered controls.

    Default: PRIMARY slot-mem[memory] vs SUITE_COMPARE_DEFS.  a_arm=WIDE with
    compare=WIDE_COMPARE_DEFS gives the widened-K16 control family.
    """
    a_arm = a_arm or PRIMARY
    compare = compare or SUITE_COMPARE_DEFS
    rows_a = _filt(_rows(budget, a_arm, a_mode, suite), subset)
    out = {"label": label or suite, "suite": suite, "subset": dict(subset or {}),
           "arm": a_arm, "mode": a_mode,
           "n": len(rows_a), "threshold": threshold, "holm_m": HOLM_M_SUITE,
           "floor": FACT_FLOOR, "comparisons": {}}
    if not rows_a:
        out.update({"a_acc": None, "all_controls_cleared": False, "threshold_met": False,
                    "passed": False, "note": "no rows"})
        return out
    ag = _agg(rows_a)
    out.update({"a_k": ag["k"], "a_acc": ag["top1"], "collision_rate": ag["collision_rate"],
                "collision_share_of_errors": ag["collision_share_of_errors"]})
    ps, keys = [], []
    for key, b_arm, b_mode, lab in compare:
        rows_b = _filt(_rows(budget, b_arm, b_mode, suite), subset)
        pt = _top1_pair(rows_a, rows_b)
        ct = p8.cont_pair_test(rows_a, rows_b, field="nll_cand", n_boot=int(N_BOOT))
        out["comparisons"][key] = {"label": lab, "a": a_arm, "a_mode": a_mode,
                                   "b": b_arm, "b_mode": b_mode, "top1": pt, "nll": ct}
        ps.append(float(pt["mcnemar_exact_p"]))
        keys.append(key)
    adjs = sc.holm(ps)
    for key, pa in zip(keys, adjs):
        rec = out["comparisons"][key]
        pt = rec["top1"]
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        ci_task = pt["task_bootstrap_ci_pp"]
        improving = pt["diff_pp"] > 0
        ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
        ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
        rec["holm_adjusted_p"] = round(float(pa), 6)
        rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
        rec["ci_task_excludes_zero"] = bool(ci_task_excl)
        rec["candidate_acc"] = pt["a_acc"]
        rec["informative_floor"] = FACT_FLOOR
        rec["cleared_gain"] = bool(improving and ci_cl_excl and ci_task_excl and
                                   float(pa) < 0.05 and pt["a_acc"] >= FACT_FLOOR)
        rec["direction"] = "gain" if improving else ("loss" if pt["diff_pp"] < 0 else "tie")
    all_cleared = bool(all(out["comparisons"][k]["cleared_gain"] for k in keys))
    tmet = (threshold is None) or bool(ag["top1"] >= float(threshold))
    out.update({"all_controls_cleared": all_cleared, "threshold_met": bool(tmet),
                "passed": bool(all_cleared and tmet)})
    return out


def _anchor_family(budget):
    """Frozen E10b anchor suite (600) family: 5 pre-registered comparisons, Holm m=5."""
    out = {"label": "anchor (frozen E10b/E10 test suite, 600 tasks)", "suite": SUITE_ANCHOR,
           "n": SUITE_N[SUITE_ANCHOR], "holm_m": HOLM_M_ANCHOR, "fact_floor": FACT_FLOOR,
           "primary_top1_min": ANCHOR_TOP1_MIN, "comparisons": {}}
    ra = _rows(budget, PRIMARY, "memory", SUITE_ANCHOR)
    ag = _agg(ra)
    out.update({"a_k": ag["k"], "a_acc": ag["top1"]})
    ps, keys = [], []
    for a_arm, a_mode, b_arm, b_mode, label, kind in ANCHOR_COMPARISONS:
        ra = _rows(budget, a_arm, a_mode, SUITE_ANCHOR)
        if kind == "paired":
            rb = _rows(budget, b_arm, b_mode, SUITE_ANCHOR)
            pt = _top1_pair(ra, rb)
            ct = p8.cont_pair_test(ra, rb, field="nll_cand", n_boot=int(N_BOOT))
            pt["paired_task_rows"] = True
            pt["fisher_exact_p"] = None
            pt["method"] = "paired (exact two-sided McNemar + task & book-cluster bootstrap 95% CIs)"
            pval = pt["mcnemar_exact_p"]
        else:
            paired_rows = None
            if budget == FAST:
                fr = e10c._e10_fast_fact_rows(b_arm, b_mode)
                paired_rows = fr["test"] if fr is not None else None
            if paired_rows is not None:
                pt = e10c._top1_vs_ref(ra, paired_rows=paired_rows)
                ct = p8.cont_pair_test(ra, paired_rows, field="nll_cand", n_boot=int(N_BOOT))
            else:
                ref_pb = e10c._e10_ref_fact_per_book(b_arm, b_mode, suite="test", split=None)
                pt = e10c._top1_vs_ref(ra, ref_pb=ref_pb)
                ct = None
            pval = pt["mcnemar_exact_p"] if pt.get("paired_task_rows") else pt["fisher_exact_p"]
        key = f"{a_arm}[{a_mode}]_vs_{b_arm}[{b_mode}]"
        out["comparisons"][key] = {"label": label, "a": a_arm, "a_mode": a_mode, "b": b_arm,
                                   "b_mode": b_mode, "kind": kind, "top1": pt, "nll": ct}
        ps.append(float(pval)); keys.append(key)
    adjs = sc.holm(ps)
    for key, pa in zip(keys, adjs):
        rec = out["comparisons"][key]
        pt = rec["top1"]
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        ci_task = pt.get("task_bootstrap_ci_pp")
        improving = pt["diff_pp"] > 0
        ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
        ci_task_excl = None if ci_task is None else ((ci_task[0] > 0) if improving else (ci_task[1] < 0))
        rec["holm_adjusted_p"] = round(float(pa), 6)
        rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
        rec["ci_task_excludes_zero"] = ci_task_excl
        rec["candidate_acc"] = pt["a_acc"]
        rec["informative_floor"] = FACT_FLOOR
        rec["cleared_gain"] = bool(improving and ci_cl_excl and (ci_task_excl is not False) and
                                   float(pa) < 0.05 and pt["a_acc"] >= FACT_FLOOR)
        rec["direction"] = "gain" if improving else ("loss" if pt["diff_pp"] < 0 else "tie")
    f_keys = sorted(out["comparisons"])
    f_ad = [k for k in f_keys if k != f"{PRIMARY}[memory]_vs_{PRIMARY}[memoff]"]
    out["cleared_f_a_to_f_d"] = bool(all(out["comparisons"][k]["cleared_gain"] for k in f_ad) and
                                     len(f_ad) == 4)
    out["cleared_f_e"] = bool(out["comparisons"][f"{PRIMARY}[memory]_vs_{PRIMARY}[memoff]"]["cleared_gain"])
    out["pooled_top1_min_met"] = bool(ag["top1"] >= ANCHOR_TOP1_MIN)
    out["primary_cleared"] = bool(out["cleared_f_a_to_f_d"] and out["pooled_top1_min_met"])
    return out


def _no_harm_block(budget, ref_lang, evs):
    """No-harm families (cloze_open, cloze_mc, recall_near) vs read-only e10-plain, Holm m=3."""
    others = {}
    for fam in NO_HARM_FAMILIES:
        recs = {}
        ps_h = []
        for arm in ARMS:
            rows_a = e10c._fams_rows(evs[arm], fam)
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
                p = e10c.fisher_two_sided(k_a, n_a - k_a, k_ref, n_ref - k_ref)
                pt = {"n": n_a, "a_k": k_a, "a_acc": round(k_a / n_a, 4),
                      "b_k": k_ref, "b_acc": round(k_ref / n_ref, 4),
                      "diff_pp": round(100.0 * (k_a / n_a - k_ref / n_ref), 2),
                      "mcnemar_exact_p": None, "fisher_exact_p": round(float(p), 6),
                      "cluster_bootstrap_pooled_ci_pp": None, "task_bootstrap_ci_pp": None,
                      "paired_task_rows": False,
                      "method": "unpaired exact two-sided Fisher on pooled counts vs read-only "
                                "E10 full results"}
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
    return others


def _recall_block(budget, ref_lang, evs):
    rfam = {}
    for a, b, label in RECALL_COMPARISONS:
        rows_a = e10c._fams_rows(evs[a], p8.PRIMARY_FAMILY)
        if b == E8_PLAIN_REF:
            rfam[f"{a}_vs_{b}"] = {"label": label, "a": a, "b": b, "top1": None, "nll": None,
                                   "point_only": {"a_acc": evs[a]["families"][p8.PRIMARY_FAMILY]["summary"]["acc"],
                                                  "b_acc": e10c._e8_recall_far_acc()}}
            continue
        ref_rows = ref_lang[b]["rows"].get("recall_far") if ref_lang[b].get("rows") else None
        if ref_rows is not None:
            pt = _top1_pair(rows_a, ref_rows)
            pt["paired_task_rows"] = True
            pt["fisher_exact_p"] = None
            ct = p8.cont_pair_test(rows_a, ref_rows, field="nll_per_token", n_boot=int(N_BOOT))
            pval = pt["mcnemar_exact_p"]
        else:
            pb = e10c._e10_ref_recall_per_book(b)
            pt = e10c._top1_vs_ref(rows_a, ref_pb=pb)
            ct = None
            pval = pt["fisher_exact_p"]
        rfam[f"{a}_vs_{b}"] = {"label": label, "a": a, "b": b, "top1": pt, "nll": ct}
    ps = []
    for k, rec in rfam.items():
        if not rec.get("top1"):
            continue
        pt = rec["top1"]
        ps.append(float(pt["mcnemar_exact_p"] if pt.get("paired_task_rows") else pt["fisher_exact_p"]))
    adjs = sc.holm(ps)
    it = iter(adjs)
    for k, rec in rfam.items():
        if not rec.get("top1"):
            continue
        pa = next(it)
        pt = rec["top1"]
        rec["holm_adjusted_p"] = round(float(pa), 6)
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        improving = pt["diff_pp"] > 0
        ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
        rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
        rec["cleared_gain"] = bool(improving and ci_cl_excl and float(pa) < 0.05 and pt["a_acc"] >= 0.05)
        rec["harm"] = bool((not improving) and ci_cl_excl and float(pa) < 0.05)
    return rfam


def e12_reading(lang_harm, anchor_ok, single_fact_ok, axis_threshold: dict,
                axis_cleared: dict, axis_collision: dict, wide_repair_ok: bool):
    """Pre-registered E12 reading cascade (fixed before any run).

    Hard cascade: language_harm > anchor > single_fact_regression.  Then, with the primary's
    capacity (axis2 K thresholds) and binding (axis2 K=8 collision bar + both distractor
    thresholds + distractor collision bar) evaluated:
      capacity_ok and binding_ok -> GENERALIZES if all axis controls cleared else UNCLEARED
      capacity_ok and not binding_ok -> BINDING_FAILED
      capacity fails -> K16_ONLY if the widened K=16 control passes the multi-fact/distractor
                        repair (thresholds + collision bars + its own controls + language
                        clean per summarize), else SLOT_MEM_FAILED
    """
    capacity_ok = bool(axis_threshold.get("axis2", False))
    binding_ok = bool(axis_collision.get("axis2_k8", False) and
                      axis_threshold.get("axis3_distract", False) and
                      axis_collision.get("distract", False))
    all_controls = bool(all(bool(v) for v in axis_cleared.values()))
    crit = [
        ("language_harm", bool(lang_harm), READ_LANG_HARM),
        ("anchor", not bool(anchor_ok), READ_ANCHOR_FAILED),
        ("single_fact_regression", not bool(single_fact_ok), READ_SINGLEFACT_REGRESSION),
    ]
    failed_hard = [n for n, bad, _ in crit if bad]
    failed_axes = list(failed_hard)
    for k in ("axis1", "axis2", "axis3_gap", "axis3_distract", "axis4"):
        if (not axis_threshold[k] or not axis_cleared[k]) and k not in failed_axes:
            failed_axes.append(k)
    if not axis_collision.get("axis2_k8", False) and "axis2_collision" not in failed_axes:
        failed_axes.append("axis2_collision")
    if not axis_collision.get("distract", False) and "distract_collision" not in failed_axes:
        failed_axes.append("distract_collision")
    if failed_hard:
        label = dict((n, lab) for n, _, lab in crit)[failed_hard[0]]
    elif capacity_ok and binding_ok:
        if all_controls:
            label = READ_GENERALIZES
        else:
            label = READ_UNCLEARED
            if "controls_uncleared" not in failed_axes:
                failed_axes.append("controls_uncleared")
    else:
        if capacity_ok and not binding_ok:
            label = READ_BINDING_FAILED
        elif wide_repair_ok:
            label = READ_K16_ONLY
        else:
            label = READ_SLOT_MEM_FAILED
    return {"reading": label, "failed_axes": failed_axes, "hard_failures": failed_hard,
            "capacity_ok": capacity_ok, "binding_ok": binding_ok,
            "all_controls_cleared": all_controls,
            "uncleared_controls": [k for k in ("axis1", "axis2", "axis3_gap", "axis3_distract",
                                               "axis4") if axis_threshold[k] and not axis_cleared[k]]}


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    t0 = time.time()
    res = {"schema": "plastic_8k_2l_e12_results_v1", "created_utc": now_utc(), "card_e12": CARD,
           "budget": budget, "budget_spec": budget_spec(budget), "seed": SEED,
           "data_seed": DATA_SEED, "plan_seed": PLAN_SEED, "suite_seed": SUITE_SEED,
           "protocol": PROTOCOL, "module": MODULE, "evidence_label": EVIDENCE_LABEL[budget],
           "objective_spec": {
               "loss": "CE_ntp + 0.01 * mean_{5 slots} CE_fact(slot)",
               "lam_fact": LAM_FACT, "fact_slots_per_step": N_FACT_SLOTS,
               "slot_names": list(TRAIN_SLOT_NAMES),
               "slot2_kinds": list(SLOT2_KINDS),
               "ntp": "8 frozen 256-token windows (2,048 targets), plain forward for all 4 arms",
               "fact_path": "memory tokens written from the task's writer input (slot arms: "
                            "slot-resolved for multi-fact segments, E11 pooled for single-"
                            "segment inputs; wide arm: K=16 pooled); e12-plain: plain query "
                            "logits (no memory)",
               "note": "objective convention identical to E10/E10b/E10c/E11: CE_ntp + "
                       "0.01*CE_fact; E12 applies 0.01 to the mean over the 5 pre-registered "
                       "fact slots (slot 2 = multi K=2/4/8 + distract_entity + distract_object)"},
           "interface_spec": interface_spec(), "efficiency_spec": efficiency_spec(),
           "arms_in_summary": list(ARMS), "arms": {}, "readonly_e10_refs": {},
           "anchor_family": {}, "axes": {}, "language_health": {}, "no_harm_families": {},
           "retention_guard": {}, "memoff_parity": {}, "forced_memory_stress": None,
           "recall_family_secondary": {}, "diagnostics": {}, "fast_gate": None,
           "reading": None, "reading_detail": {}, "mechanical_full_rule_reading": None}

    # ---- arms (ruler evals + val + trains + fact summaries)
    evs = {}
    for arm in ARMS:
        p = evals_dir(budget) / f"{eval_tag(arm)}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing E11 ruler eval {p}")
        evs[arm] = _read_json(p)
        tr = _read_json(train_dir(budget, arm) / "train.json")
        vp = val_dir(budget) / f"val_{arm}.json"
        v = _read_json(vp) if vp.exists() else None
        fact_summ = {}
        for mode in FACT_MODES[arm]:
            fe = _fact_eval(budget, arm, mode)
            fact_summ[mode] = {s: fe["suites"][s]["summary"] for s in SUITES_EVAL}
        res["arms"][arm] = {
            "role": ARM_SPECS[arm]["role"], "kind": ARM_SPECS[arm]["kind"],
            "mode": ARM_SPECS[arm]["mode"], "params": ARM_SPECS[arm]["params"],
            "added_params": ARM_SPECS[arm]["added_params"],
            "param_breakdown": analytic_param_breakdown(arm),
            "flops_per_token": flops_per_token(arm),
            "checkpoint_sha256": tr.get("ckpt_sha256"), "train_step": tr.get("step"),
            "seed": tr.get("seed"), "lam_fact": tr.get("lam_fact"),
            "train": {"completed": tr.get("completed"), "step": tr.get("step"),
                      "target_steps": tr.get("target_steps"), "train_seconds": tr.get("train_seconds"),
                      "tok_per_s": tr.get("tok_per_s"), "peak_vram_mib": tr.get("peak_vram_mib"),
                      "n_params": tr.get("n_params"), "n_added_params": tr.get("n_added_params"),
                      "ckpt_sha256": tr.get("ckpt_sha256")},
            "val": v and {"val_bpb": v.get("val_bpb"), "val_nll": v.get("val_nll"),
                          "val_bpb_mem": v.get("val_bpb_mem"), "val_nll_mem": v.get("val_nll_mem")},
            "summaries": {fam: evs[arm]["families"][fam]["summary"] for fam in p8.FAMILIES},
            "attn_mass_on_memory": evs[arm].get("attn_mass_on_memory"),
            "fact_summaries": fact_summ,
            "train_diagnostics_tail": tr.get("history", [])[-3:],
        }

    # ---- anchor family (frozen E10b 600-task suite; Holm m=5, >= 90%)
    res["anchor_family"] = _anchor_family(budget)

    # ---- axes
    axes = {}

    # axis 1: held-out query templates
    ax1 = _suite_family(budget, SUITE_AXIS1, threshold=THRESH_AXIS1,
                        label="axis1 held-out query templates (pooled, 8 templates x 40)")
    ax1["wide"] = _suite_family(budget, SUITE_AXIS1, threshold=THRESH_AXIS1, a_arm=WIDE,
                                compare=WIDE_COMPARE_DEFS,
                                label="axis1 cond-mem-k16 (pooled, 8 templates x 40)")
    ax1["by_template"] = {}
    for h in range(len(HELDOUT_QUERY)):
        tkey = f"H{h}"
        sub = {"template": tkey}
        ax1["by_template"][tkey] = {
            "query_template": HELDOUT_QUERY[h],
            "modes": _mode_table(budget, SUITE_AXIS1, sub),
            "primary": _agg(_filt(_rows(budget, PRIMARY, "memory", SUITE_AXIS1), sub)),
        }
    ax1["min_template_top1"] = min(v["primary"]["top1"] for v in ax1["by_template"].values())
    axes["axis1"] = ax1

    # axis 2: multi-fact capacity / binding curve
    ax2 = {"pooled": _suite_family(budget, SUITE_AXIS2,
                                   label="axis2 multi-fact pooled (K=1,2,4,8 x 200)"),
           "wide": _suite_family(budget, SUITE_AXIS2, a_arm=WIDE, compare=WIDE_COMPARE_DEFS,
                                 label="axis2 multi-fact pooled cond-mem-k16 (K=1,2,4,8 x 200)"),
           "by_k": {}, "wide_by_k": {}}
    for K in AXIS2_KS:
        sub = {"K": int(K)}
        blk = _suite_family(budget, SUITE_AXIS2, subset=sub,
                            threshold=THRESH_AXIS2[K], label=f"axis2 multi-fact K={K}")
        blk["modes"] = _mode_table(budget, SUITE_AXIS2, sub)
        # collision bar is part of the axis-2 pass criterion at K=8
        if int(K) == 8:
            blk["collision_bar"] = COLLISION_MAX_AXIS2_K8
            blk["collision_bar_met"] = bool(blk.get("collision_rate") is not None and
                                            blk["collision_rate"] <= COLLISION_MAX_AXIS2_K8)
            blk["passed"] = bool(blk["passed"] and blk["collision_bar_met"])
        ax2["by_k"][str(K)] = blk
        wblk = _suite_family(budget, SUITE_AXIS2, subset=sub, threshold=THRESH_AXIS2[K],
                             a_arm=WIDE, compare=WIDE_COMPARE_DEFS,
                             label=f"axis2 K={K} cond-mem-k16")
        if int(K) == 8:
            wblk["collision_bar"] = COLLISION_MAX_AXIS2_K8
            wblk["collision_bar_met"] = bool(wblk.get("collision_rate") is not None and
                                             wblk["collision_rate"] <= COLLISION_MAX_AXIS2_K8)
            wblk["passed"] = bool(wblk["passed"] and wblk["collision_bar_met"])
        ax2["wide_by_k"][str(K)] = wblk
    axes["axis2"] = ax2

    # axis 3a: longer writer gaps
    ax3g = {"pooled": _suite_family(budget, SUITE_AXIS3_GAP,
                                    label="axis3_gap pooled (g=0,64,192,448,704 x 120)"),
            "wide": _suite_family(budget, SUITE_AXIS3_GAP, a_arm=WIDE, compare=WIDE_COMPARE_DEFS,
                                  label="axis3_gap pooled cond-mem-k16"),
            "by_gap": {}, "by_gap_modes": {}, "wide_by_gap": {}}
    for g in AXIS3_GAPS:
        sub = {"gap": int(g)}
        blk = _suite_family(budget, SUITE_AXIS3_GAP, subset=sub,
                            threshold=THRESH_AXIS3_GAP[g], label=f"axis3_gap g={g}")
        blk["modes"] = _mode_table(budget, SUITE_AXIS3_GAP, sub)
        ax3g["by_gap"][str(g)] = blk
        ax3g["wide_by_gap"][str(g)] = _suite_family(
            budget, SUITE_AXIS3_GAP, subset=sub, threshold=THRESH_AXIS3_GAP[g], a_arm=WIDE,
            compare=WIDE_COMPARE_DEFS, label=f"axis3_gap g={g} cond-mem-k16")
    # g=704 is the held-out extrapolation bucket; the other buckets are trained gaps
    ax3g["trained_gaps_ok"] = bool(all(ax3g["by_gap"][str(g)]["passed"] for g in (0, 64, 192, 448)))
    ax3g["extrapolated_gap_704_ok"] = bool(ax3g["by_gap"]["704"]["passed"])
    axes["axis3_gap"] = ax3g

    # axis 3b: distractor facts
    ax3d = {"pooled": _suite_family(budget, SUITE_AXIS3_DISTRACT,
                                    label="axis3_distract pooled (same-entity + same-object)"),
            "wide": _suite_family(budget, SUITE_AXIS3_DISTRACT, a_arm=WIDE,
                                  compare=WIDE_COMPARE_DEFS,
                                  label="axis3_distract pooled cond-mem-k16"),
            "by_kind": {}, "wide_by_kind": {}}
    for kind in AXIS3_DISTRACT_KINDS:
        sub = {"kind": kind}
        blk = _suite_family(budget, SUITE_AXIS3_DISTRACT, subset=sub,
                            threshold=THRESH_AXIS3_DISTRACT[kind],
                            label=f"axis3_distract {kind}")
        blk["modes"] = _mode_table(budget, SUITE_AXIS3_DISTRACT, sub)
        if kind == AXIS3_DISTRACT_KINDS[0]:
            blk["collision_bar"] = COLLISION_MAX_DISTRACT
            blk["collision_bar_met"] = bool(blk.get("collision_rate") is not None and
                                            blk["collision_rate"] <= COLLISION_MAX_DISTRACT)
            blk["passed"] = bool(blk["passed"] and blk["collision_bar_met"])
        ax3d["by_kind"][kind] = blk
        wblk = _suite_family(budget, SUITE_AXIS3_DISTRACT, subset=sub,
                             threshold=THRESH_AXIS3_DISTRACT[kind], a_arm=WIDE,
                             compare=WIDE_COMPARE_DEFS,
                             label=f"axis3_distract {kind} cond-mem-k16")
        if kind == AXIS3_DISTRACT_KINDS[0]:
            wblk["collision_bar"] = COLLISION_MAX_DISTRACT
            wblk["collision_bar_met"] = bool(wblk.get("collision_rate") is not None and
                                             wblk["collision_rate"] <= COLLISION_MAX_DISTRACT)
            wblk["passed"] = bool(wblk["passed"] and wblk["collision_bar_met"])
        ax3d["wide_by_kind"][kind] = wblk
    axes["axis3_distract"] = ax3d

    # axis 4: natural prose query (secondary language bridge, but pre-registered criterion)
    ax4 = _suite_family(budget, SUITE_AXIS4, threshold=THRESH_AXIS4,
                        label="axis4 natural prose query (200)")
    ax4["modes"] = _mode_table(budget, SUITE_AXIS4)
    ax4["wide"] = _suite_family(budget, SUITE_AXIS4, threshold=THRESH_AXIS4, a_arm=WIDE,
                                compare=WIDE_COMPARE_DEFS,
                                label="axis4 natural prose query cond-mem-k16 (200)")
    axes["axis4"] = ax4
    res["axes"] = axes

    # ---- axis pass flags & language health
    axis_threshold = {
        "axis1": bool(axes["axis1"]["threshold_met"]),
        "axis2": bool(all(axes["axis2"]["by_k"][str(K)]["threshold_met"] for K in AXIS2_KS)),
        "axis3_gap": bool(all(axes["axis3_gap"]["by_gap"][str(g)]["threshold_met"] for g in AXIS3_GAPS)),
        "axis3_distract": bool(all(axes["axis3_distract"]["by_kind"][k]["threshold_met"]
                                   for k in AXIS3_DISTRACT_KINDS)),
        "axis4": bool(axes["axis4"]["threshold_met"]),
    }
    axis_cleared = {
        "axis1": bool(axes["axis1"]["all_controls_cleared"]),
        "axis2": bool(all(axes["axis2"]["by_k"][str(K)]["all_controls_cleared"] for K in AXIS2_KS)),
        "axis3_gap": bool(all(axes["axis3_gap"]["by_gap"][str(g)]["all_controls_cleared"]
                              for g in AXIS3_GAPS)),
        "axis3_distract": bool(all(axes["axis3_distract"]["by_kind"][k]["all_controls_cleared"]
                                   for k in AXIS3_DISTRACT_KINDS)),
        "axis4": bool(axes["axis4"]["all_controls_cleared"]),
    }
    axis_collision = {
        "axis2_k8": bool(axes["axis2"]["by_k"]["8"].get("collision_bar_met", False)),
        "distract": bool(axes["axis3_distract"]["by_kind"][AXIS3_DISTRACT_KINDS[0]]
                         .get("collision_bar_met", False)),
    }
    single_fact_ok = bool(axes["axis1"]["passed"] and
                          all(axes["axis3_gap"]["by_gap"][str(g)]["passed"] for g in AXIS3_GAPS) and
                          axes["axis4"]["passed"])
    wide_capacity_ok = bool(all(axes["axis2"]["wide_by_k"][str(K)]["threshold_met"]
                                for K in AXIS2_KS))
    wide_collision = {
        "axis2_k8": bool(axes["axis2"]["wide_by_k"]["8"].get("collision_bar_met", False)),
        "distract": bool(axes["axis3_distract"]["wide_by_kind"][AXIS3_DISTRACT_KINDS[0]]
                         .get("collision_bar_met", False)),
    }
    wide_binding_ok = bool(wide_collision["axis2_k8"] and
                           all(axes["axis3_distract"]["wide_by_kind"][k]["threshold_met"]
                               for k in AXIS3_DISTRACT_KINDS) and wide_collision["distract"])
    wide_controls_ok = bool(
        all(axes["axis2"]["wide_by_k"][str(K)]["all_controls_cleared"] for K in AXIS2_KS) and
        all(axes["axis3_distract"]["wide_by_kind"][k]["all_controls_cleared"]
            for k in AXIS3_DISTRACT_KINDS))

    # ---- language-health family (lm_block BPB, NI +0.02 vs read-only E10 refs; Holm m=4)
    ref_lang = {ref: e10c._e10_ref_lang(budget, ref) for ref in (E10_PLAIN_REF, E10_PARAM_PLAIN_REF)}
    lfam = {}
    for a, ref, label in LM_COMPARISONS:
        rec = e10c._lm_vs_plain_one(evs[a], budget, ref_lang[ref])
        rec.update({"label": label, "a": a, "b": ref,
                    "reference_source": ref_lang[ref]["source"],
                    "reference_source_sha256": ref_lang[ref]["source_sha256"]})
        lfam[f"{a}_vs_{ref}"] = rec
    res["language_health"]["lm_family"] = {
        "endpoint": ("lm_block BPB on the frozen 8k ruler v1 (29 blocks x 8192 tokens; "
                     "non-inferiority margin +0.02 BPB; Holm m=6; every E12 arm evaluated on its "
                     "STANDARD PLAIN PATH); fast: paired 29-book block bootstrap + task "
                     "bootstrap CI vs E10 fast eval rows; full: point diff vs read-only E10 "
                     "full results (E10 protocol point-only convention)"),
        "holm_m": HOLM_M_LM, "ni_margin_bpb": LANG_NI_MARGIN_BPB, "comparisons": lfam}
    lm_vs_plain = {}
    for arm in ARMS:
        r = e10c._lm_vs_plain_one(evs[arm], budget, ref_lang[E10_PLAIN_REF])
        lm_vs_plain[arm] = {"lm_block_bpb_diff_vs_plain": r["mean_diff_bpb"],
                            "lm_block_ci": r["ci_block_bootstrap"],
                            "lm_block_task_ci": r["task_bootstrap_ci"],
                            "lm_block_paired": r["paired_block_rows"],
                            "cleared_non_inferior": r["cleared_non_inferior"],
                            "lm_block_harm": r["harm"], "bpb_arm": r["bpb_a"],
                            "bpb_e10_plain": r["bpb_b"]}
    res["language_health"]["lm_vs_plain_all_arms"] = lm_vs_plain
    res["no_harm_families"] = {
        "comparator": E10_PLAIN_REF, "holm_m": HOLM_M_HARM,
        "families": _no_harm_block(budget, ref_lang, evs),
        "note": ("no-harm families vs the read-only E10 plain reference; fast: paired exact "
                 "McNemar + cluster CI (E10 fast rows); full: unpaired exact two-sided Fisher "
                 "on pooled counts")}
    nh_harm_arms = sorted({a for fam in NO_HARM_FAMILIES for a, rec in
                           res["no_harm_families"]["families"][fam].items() if rec["harm"]})
    l_a = lfam[f"{PRIMARY}_vs_{E10_PLAIN_REF}"]
    l_b = lfam[f"{PRIMARY}_vs_{E10_PARAM_PLAIN_REF}"]
    lang_harm = bool(any(lfam[k]["harm"] for k in lfam) or nh_harm_arms)
    # retention guard (per arm)
    ret = {}
    for arm in ARMS:
        lmok = not lm_vs_plain[arm]["lm_block_harm"]
        fam_ok = all(not res["no_harm_families"]["families"][fam][arm]["harm"]
                     for fam in NO_HARM_FAMILIES)
        ret[arm] = {"lm_block_no_harm": bool(lmok), "no_harm_families_clean": bool(fam_ok),
                    "healthy": bool(lmok and fam_ok)}
    res["retention_guard"] = ret
    retention_ok = all(v["healthy"] for v in ret.values())
    # @memoff parity (primary)
    mo_path = evals_dir(budget) / f"{eval_tag(PRIMARY, 'memoff')}.json"
    mo = _read_json(mo_path) if mo_path.exists() else None
    memoff_parity = None
    if mo is not None:
        bpb_std = evs[PRIMARY]["families"]["lm_block"]["summary"]["bpb"]
        bpb_mo = mo["families"]["lm_block"]["summary"]["bpb"]
        memoff_parity = {
            "bpb_standard": bpb_std, "bpb_memoff": bpb_mo,
            "diff_standard_minus_memoff": round(float(bpb_std - bpb_mo), 6),
            "row_identical_to_standard": bool(bpb_std == bpb_mo),
            "bpb_memoff_vs_e10_plain_plus_margin": round(float(bpb_mo - ref_lang[E10_PLAIN_REF]["summaries"]["lm_block"]["bpb"]), 6),
            "ok": bool(bpb_mo <= ref_lang[E10_PLAIN_REF]["summaries"]["lm_block"]["bpb"] + LANG_NI_MARGIN_BPB)}
        res["memoff_parity"] = memoff_parity
    memoff_ok = bool(memoff_parity and memoff_parity["ok"])
    lang_ok = bool((not lang_harm) and retention_ok and memoff_ok)
    res["language_health"]["language_ok"] = lang_ok
    res["language_health"]["no_harm_harm_arms"] = nh_harm_arms
    res["language_health"]["retention_ok"] = bool(retention_ok)
    res["language_health"]["memoff_parity_ok"] = bool(memoff_ok)
    wide_lm_keys = [k for k in lfam if k.startswith(f"{WIDE}_vs_")]
    wide_lm_harm = bool(any(lfam[k]["harm"] for k in wide_lm_keys))
    wide_nh_harm = bool(any(res["no_harm_families"]["families"][fam][WIDE]["harm"]
                            for fam in NO_HARM_FAMILIES))
    wide_language_clean = bool((not wide_lm_harm) and (not wide_nh_harm))
    wide_repair_ok = bool(wide_capacity_ok and wide_binding_ok and wide_controls_ok and
                          wide_language_clean)

    # ---- forced-memory stress diagnostic (primary @forced_mem; descriptive)
    stress = None
    fp = evals_dir(budget) / f"{eval_tag(PRIMARY, 'forced_mem')}.json"
    if fp.exists():
        pev = _read_json(fp)
        std = evs[PRIMARY]
        sb = {"arm": PRIMARY, "plug": "forced_mem", "mode": pev.get("mode"),
              "mode_description": pev.get("mode_description"),
              "summaries": {fam: pev["families"][fam]["summary"] for fam in p8.FAMILIES},
              "attn_mass_on_memory": pev.get("attn_mass_on_memory"), "families": {}}
        lb = p8.cont_pair_test(e10c._fams_rows(pev, "lm_block"), e10c._fams_rows(std, "lm_block"),
                               field="bpb", n_boot=int(N_BOOT))
        sb["lm_block_forced_vs_standard"] = {
            "mean_diff_bpb": lb["mean_diff"], "ci": lb["cluster_bootstrap_ci"],
            "task_ci": lb["task_bootstrap_ci"],
            "forced_harm": bool(lb["mean_diff"] > LANG_NI_MARGIN_BPB and lb["cluster_bootstrap_ci"][0] > 0.0),
            "forced_ni_cleared": bool(lb["mean_diff"] <= LANG_NI_MARGIN_BPB and lb["cluster_bootstrap_ci"][1] <= LANG_NI_MARGIN_BPB)}
        ps_s, keys_s = [], []
        for fam in NO_HARM_FAMILIES:
            pt = _top1_pair(e10c._fams_rows(pev, fam), e10c._fams_rows(std, fam))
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

    # ---- secondary recall_far family (Holm m=3; floor 5%)
    rfam = _recall_block(budget, ref_lang, evs)
    res["recall_family_secondary"] = {
        "endpoint": ("recall_far span-exact top-1 (frozen 8k ruler v1, 232 tasks; secondary; "
                     "paired exact McNemar + 29-book cluster bootstrap + task bootstrap 95% CI; "
                     "Holm m=3; floor >= 5%; fast: paired E10 fast rows / full: E10 per-book "
                     "counts + exact Fisher)"),
        "holm_m": HOLM_M_RECALL, "recall_far_floor": 0.05, "comparisons": rfam}

    # ---- diagnostics (primary memory path per suite + ruler attn)
    diag = {}
    for mode in FACT_MODES[PRIMARY]:
        d = {}
        try:
            fe = _fact_eval(budget, PRIMARY, mode)
            for s in SUITES_EVAL:
                d[s] = fe["suites"][s].get("diagnostics") or {}
        except FileNotFoundError:
            pass
        diag[f"primary_{mode}"] = d
    for arm in ARMS:
        diag[f"{arm}_ruler_attn"] = evs[arm].get("attn_mass_on_memory")
    res["diagnostics"] = diag

    # ---- MDE
    res["mde"] = {
        "anchor_n": SUITE_N[SUITE_ANCHOR],
        "fact_chance_floor": 0.25, "fact_floor": FACT_FLOOR,
        "anchor_top1_min": ANCHOR_TOP1_MIN,
        "axis1_n": SUITE_N[SUITE_AXIS1], "axis1_threshold": THRESH_AXIS1,
        "axis2_n_per_k": AXIS2_PER_K, "axis2_thresholds": {str(k): v for k, v in THRESH_AXIS2.items()},
        "axis3_gap_n_per_gap": AXIS3_PER_GAP,
        "axis3_gap_thresholds": {str(k): v for k, v in THRESH_AXIS3_GAP.items()},
        "axis3_distract_n_per_kind": AXIS3_DISTRACT_PER_KIND,
        "axis3_distract_thresholds": dict(THRESH_AXIS3_DISTRACT),
        "axis4_n": SUITE_N[SUITE_AXIS4], "axis4_threshold": THRESH_AXIS4,
        "note": ("4-way candidate chance level is 25%; all axis thresholds are pre-registered "
                 "absolute top-1 bars; controls must additionally clear (gain, cluster & task "
                 "CI exclude 0, Holm p<.05 within the suite family m=4, acc >= 30% floor)."),
    }

    # ---- fast gate (pre-registered; E8/E10 gate convention, 4 criteria)
    gate = None
    if budget == FAST:
        trs = {a: _read_json(train_dir(FAST, a) / "train.json") for a in ARMS}
        crit_i = True
        per_arm = {}
        for a in ARMS:
            h = trs[a].get("history", [])
            ces = [float(r["ce_ntp"]) for r in h if "ce_ntp" in r]
            finite = all(math.isfinite(float(r.get("loss", float("nan")))) for r in h)
            dec = bool(len(ces) >= 2 and ces[-1] < ces[0])
            per_arm[a] = {"completed": bool(trs[a].get("completed")), "steps": trs[a].get("step"),
                          "ce_ntp_first": ces[0] if ces else None,
                          "ce_ntp_last": ces[-1] if ces else None,
                          "ce_ntp_decreased": dec, "finite": bool(finite),
                          "lam_fact": trs[a].get("lam_fact")}
            crit_i = bool(crit_i and trs[a].get("completed") and finite and dec)
        # (ii) mechanism engaged
        def _tail_mean(a, key):
            h = [r for r in trs[a].get("history", []) if key in r]
            k = max(1, len(h) // 4)
            return float(np.mean([float(r[key]) for r in h[-k:]])) if h else None
        mech = {}
        for a in (PRIMARY, SHUFFLED, WIDE):
            mech[a] = {"mem_norm_tail": _tail_mean(a, "mem_norm"),
                       "mem_task_diff_tail": _tail_mean(a, "mem_task_diff"),
                       "attn_last_L0_tail": _tail_mean(a, "attn_mass_mem_last_L0"),
                       "attn_last_L1_tail": _tail_mean(a, "attn_mass_mem_last_L1")}
        pv = mech[PRIMARY]
        attn_mean = float(np.mean([pv["attn_last_L0_tail"], pv["attn_last_L1_tail"]]))
        crit_ii = bool(pv["mem_norm_tail"] is not None and pv["mem_norm_tail"] > MEM_NORM_MIN and
                       pv["mem_task_diff_tail"] is not None and pv["mem_task_diff_tail"] > 0.01 and
                       attn_mean > ATTN_UNUSED_MASS and
                       mech[SHUFFLED]["mem_norm_tail"] is not None and
                       mech[SHUFFLED]["mem_norm_tail"] > MEM_NORM_MIN and
                       mech[WIDE]["mem_norm_tail"] is not None and
                       mech[WIDE]["mem_norm_tail"] > MEM_NORM_MIN)
        bpb_p = evs[PRIMARY]["families"]["lm_block"]["summary"]["bpb"]
        bpb_all_arms = {a: evs[a]["families"]["lm_block"]["summary"]["bpb"] for a in ARMS}
        crit_iii = bool(bpb_p <= E8_PLAIN_FAST_BPB + FAST_BPB_TOL and
                        bpb_p <= E10_FAST_PLAIN_BPB + FAST_BPB_TOL and
                        all(v <= E10_FAST_PLAIN_BPB + FAST_BPB_TOL
                            for v in bpb_all_arms.values()))
        au = _read_json(AUDIT_PATH) if AUDIT_PATH.exists() else None
        crit_iv = bool(au is not None and au.get("all_ok") is True)
        lam_ok = all(abs(float(trs[a].get("lam_fact", -1)) - LAM_FACT) < 1e-12 for a in ARMS)
        gate = {"criteria": {
            "i_all_completed_finite_loss_decreased": bool(crit_i),
            "ii_mechanism_engaged": bool(crit_ii),
            "iii_objective_language_sanity": bool(crit_iii),
            "iv_audit_ok": bool(crit_iv)},
            "per_arm": per_arm, "mechanism": mech, "attn_last_mean_tail": round(attn_mean, 6),
            "bpb_primary_plain_path": bpb_p, "e8_fast_plain_ref": E8_PLAIN_FAST_BPB,
            "e10_fast_plain_ref": E10_FAST_PLAIN_BPB, "fast_bpb_tol": FAST_BPB_TOL,
            "lam_fact_all_arms": bool(lam_ok), "audit_all_ok": crit_iv,
            "passed": bool(crit_i and crit_ii and crit_iii and crit_iv and lam_ok)}
        gate["verdict"] = FAST_GATE_OK if gate["passed"] else FAST_GATE_FAIL
        res["fast_gate"] = gate

    # ---- reading
    anchor_ok = bool(res["anchor_family"]["primary_cleared"] and
                     res["anchor_family"]["cleared_f_a_to_f_d"])
    rd = e12_reading(lang_harm or not lang_ok, anchor_ok, single_fact_ok, axis_threshold,
                     axis_cleared, axis_collision, wide_repair_ok)
    au = _read_json(AUDIT_PATH) if AUDIT_PATH.exists() else None
    audit_ok = bool(au is not None and au.get("all_ok") is True)
    if not audit_ok:
        rd["reading"] = rd["reading"] + "_AUDIT_NOT_OK"
    res["mechanical_full_rule_reading"] = rd if budget == FULL else {
        **rd, "scope": "FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE (mechanical application of the "
                       "full-budget rule to 300-step numbers; NOT a semantic reading)"}
    res["reading_detail"] = {
        "audit_ok": audit_ok, "anchor_ok": anchor_ok,
        "anchor_top1": res["anchor_family"]["a_acc"],
        "anchor_f_a_to_f_d_cleared": res["anchor_family"]["cleared_f_a_to_f_d"],
        "lang_harm": bool(lang_harm), "lang_ok": bool(lang_ok),
        "retention_ok": bool(retention_ok), "memoff_ok": bool(memoff_ok),
        "single_fact_ok": bool(single_fact_ok),
        "capacity_ok": bool(rd.get("capacity_ok", False)),
        "binding_ok": bool(rd.get("binding_ok", False)),
        "wide_capacity_ok": bool(wide_capacity_ok), "wide_binding_ok": bool(wide_binding_ok),
        "wide_controls_ok": bool(wide_controls_ok),
        "wide_language_clean": bool(wide_language_clean),
        "wide_collision": wide_collision,
        "wide_repair_ok": bool(wide_repair_ok),
        "axis_threshold_met": axis_threshold, "axis_controls_cleared": axis_cleared,
        "axis_collision": axis_collision,
        "wide_axis_accs": {
            "anchor": _agg(_rows(budget, WIDE, "memory", SUITE_ANCHOR))["top1"],
            "axis1": axes["axis1"]["wide"]["a_acc"],
            "axis2_K1": axes["axis2"]["wide_by_k"]["1"]["a_acc"],
            "axis2_K2": axes["axis2"]["wide_by_k"]["2"]["a_acc"],
            "axis2_K4": axes["axis2"]["wide_by_k"]["4"]["a_acc"],
            "axis2_K8": axes["axis2"]["wide_by_k"]["8"]["a_acc"],
            "axis2_K8_collision": axes["axis2"]["wide_by_k"]["8"].get("collision_rate"),
            "axis3_distract_entity": axes["axis3_distract"]["wide_by_kind"]["distract_entity"]["a_acc"],
            "axis3_distract_object": axes["axis3_distract"]["wide_by_kind"]["distract_object"]["a_acc"],
            "axis3_distract_entity_collision": axes["axis3_distract"]["wide_by_kind"]["distract_entity"].get("collision_rate"),
            "axis3_distract_object_collision": axes["axis3_distract"]["wide_by_kind"]["distract_object"].get("collision_rate"),
        },
        "primary_collision_rates": {
            "axis2_K2": axes["axis2"]["by_k"]["2"].get("collision_rate"),
            "axis2_K4": axes["axis2"]["by_k"]["4"].get("collision_rate"),
            "axis2_K8": axes["axis2"]["by_k"]["8"].get("collision_rate"),
            "axis3_distract_entity": axes["axis3_distract"]["by_kind"]["distract_entity"].get("collision_rate"),
            "axis3_distract_object": axes["axis3_distract"]["by_kind"]["distract_object"].get("collision_rate"),
        },
        "primary_axis_accs": {
            "anchor": res["anchor_family"]["a_acc"],
            "axis1": axes["axis1"]["a_acc"],
            "axis2_K1": axes["axis2"]["by_k"]["1"]["a_acc"],
            "axis2_K2": axes["axis2"]["by_k"]["2"]["a_acc"],
            "axis2_K4": axes["axis2"]["by_k"]["4"]["a_acc"],
            "axis2_K8": axes["axis2"]["by_k"]["8"]["a_acc"],
            "axis3_gap_0": axes["axis3_gap"]["by_gap"]["0"]["a_acc"],
            "axis3_gap_64": axes["axis3_gap"]["by_gap"]["64"]["a_acc"],
            "axis3_gap_192": axes["axis3_gap"]["by_gap"]["192"]["a_acc"],
            "axis3_gap_448": axes["axis3_gap"]["by_gap"]["448"]["a_acc"],
            "axis3_gap_704": axes["axis3_gap"]["by_gap"]["704"]["a_acc"],
            "axis3_distract_entity": axes["axis3_distract"]["by_kind"]["distract_entity"]["a_acc"],
            "axis3_distract_object": axes["axis3_distract"]["by_kind"]["distract_object"]["a_acc"],
            "axis4": axes["axis4"]["a_acc"],
        },
        "comparison_family_results": {
            "axis1_pooled": {"all_controls_cleared": axes["axis1"]["all_controls_cleared"]},
            "axis2": {str(K): {"threshold_met": axes["axis2"]["by_k"][str(K)]["threshold_met"],
                               "all_controls_cleared": axes["axis2"]["by_k"][str(K)]["all_controls_cleared"]}
                      for K in AXIS2_KS},
            "axis3_gap": {str(g): {"threshold_met": axes["axis3_gap"]["by_gap"][str(g)]["threshold_met"],
                                   "all_controls_cleared": axes["axis3_gap"]["by_gap"][str(g)]["all_controls_cleared"]}
                          for g in AXIS3_GAPS},
            "axis3_distract": {k: {"threshold_met": axes["axis3_distract"]["by_kind"][k]["threshold_met"],
                                   "all_controls_cleared": axes["axis3_distract"]["by_kind"][k]["all_controls_cleared"]}
                               for k in AXIS3_DISTRACT_KINDS},
            "axis4": {"all_controls_cleared": axes["axis4"]["all_controls_cleared"]},
        },
    }
    if budget == FAST:
        res["reading"] = gate["verdict"] if gate else FAST_GATE_FAIL
        res["reading_scope"] = "FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE"
    else:
        res["reading"] = rd["reading"]
        res["reading_scope"] = "FULL_BUDGET_PRE_REGISTERED_READING"
    res["elapsed_s"] = round(time.time() - t0, 1)
    rj, rm = results_paths(budget)
    rj.write_text(json.dumps(_jsonable(res), indent=1), encoding="utf-8")
    md = render_results_md(res, evs)
    rm.write_text(md, encoding="utf-8")
    print(f"[e12-summarize] reading={res['reading']} wrote {rj} and {rm} ({res['elapsed_s']}s)",
          flush=True)
    return res

# ===================================================================== markdown renderer
def _fmt_ci(ci):
    if ci is None:
        return "n/a"
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def _fmt_pct(x):
    return "n/a" if x is None else f"{100.0 * float(x):.2f}%"


def render_results_md(res, evs):
    L = []
    a = L.append
    a(f"# E12 multi-fact binding/capacity repair — 2L/8k selective memory-token interface (card `{res['card_e12']}`)")
    a("")
    a(f"- budget: **{res['budget']}** — {res['evidence_label']}")
    a(f"- reading: **`{res['reading']}`** (scope: {res.get('reading_scope')})")
    a(f"- seed {res['seed']} (data seed {res['data_seed']}, plan seed {res['plan_seed']}, suite seed {res['suite_seed']})")
    a(f"- objective: {res['objective_spec']['loss']} (lam_fact {res['objective_spec']['lam_fact']}, "
      f"{res['objective_spec']['fact_slots_per_step']} fact slots: {', '.join(res['objective_spec']['slot_names'])})")
    a(f"- protocol: `{res['protocol']}`; module: `{res['module']}`")
    a("")
    rd = res["reading_detail"]
    if res["budget"] == FAST and res.get("fast_gate"):
        g = res["fast_gate"]
        a("## Fast gate")
        a("")
        for k, v in g["criteria"].items():
            a(f"- {k}: **{v}**")
        a(f"- verdict: **`{g['verdict']}`** (bpb primary plain path {g['bpb_primary_plain_path']:.5f} vs E10 fast plain "
          f"{g['e10_fast_plain_ref']} / E8 fast {g['e8_fast_plain_ref']}; mechanism {g['mechanism']})")
        a("")
    a("## Arms (standard plain-path frozen 8k ruler v1)")
    a("")
    a("| arm | kind | params | env_step | val BPB | lm_block BPB | cloze_open | cloze_mc | recall_near | recall_far | attn mem (ruler) |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in res["arms_in_summary"]:
        A = res["arms"][arm]
        sm = A["summaries"]
        tr = A["train"]
        attn = A.get("attn_mass_on_memory") or {}
        am = (attn.get("lm_block") or {}).get("attn_mass_on_memory_mean")
        a(f"| {arm} | {A['kind']}/{A['mode']} | {A['params']:,} | {tr.get('step')} | "
          f"{(A['val'] or {}).get('val_bpb', 'n/a')} | {sm['lm_block']['bpb']:.5f} | "
          f"{sm['cloze_open']['acc']:.4f} | {sm['cloze_mc']['acc']:.4f} | {sm['recall_near']['acc']:.4f} | "
          f"{sm['recall_far']['correct']}/{sm['recall_far']['n']} | {am} |")
    a("")
    a("## Anchor: frozen E10b early-fact test suite (600 tasks; Holm m=5, floor 30%, >= 90% target)")
    a("")
    af = res["anchor_family"]
    a(f"primary `{PRIMARY}[memory]` pooled top-1 **{_fmt_pct(af['a_acc'])}** ({af['a_k']}/{af['n']}); "
      f"F-A..F-D cleared {af['cleared_f_a_to_f_d']}, F-E cleared {af['cleared_f_e']}, primary cleared {af['primary_cleared']}")
    a("")
    a("| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |")
    a("|---|---|---|---|---|---|---|---|")
    for k, rec in af["comparisons"].items():
        pt = rec["top1"]
        a(f"| {k} | {pt['a_acc']:.4f} | {pt['b_acc']:.4f} | {pt['diff_pp']:+.2f} | "
          f"{pt['cluster_bootstrap_pooled_ci_pp']} | {pt.get('task_bootstrap_ci_pp')} | {rec['holm_adjusted_p']} | {rec['cleared_gain']} |")
    a("")
    a("## Generalization axes")
    a("")

    def axis_table(title, blk, keyfield):
        a(f"### {title}")
        a("")
        a(f"primary acc {_fmt_pct(blk.get('a_acc'))} ({blk.get('a_k')}/{blk.get('n')}), threshold {blk.get('threshold')} "
          f"met {blk.get('threshold_met')}, all 4 controls cleared {blk.get('all_controls_cleared')}, passed {blk.get('passed')}, "
          f"collision_rate {blk.get('collision_rate')}")
        a("")
        a("| comparison | a acc | b acc | diff pp | cluster CI | task CI | p (Holm) | cleared |")
        a("|---|---|---|---|---|---|---|---|")
        for k, rec in blk["comparisons"].items():
            pt = rec["top1"]
            a(f"| {k} | {pt['a_acc']:.4f} | {pt['b_acc']:.4f} | {pt['diff_pp']:+.2f} | "
              f"{pt['cluster_bootstrap_pooled_ci_pp']} | {pt.get('task_bootstrap_ci_pp')} | {rec['holm_adjusted_p']} | {rec['cleared_gain']} |")
        a("")

    ax = res["axes"]
    a("### axis 1 — held-out query templates (trained fact template; 8 novel query phrasings x 40)")
    a("")
    axis_table("axis1 pooled", ax["axis1"], "template")
    a("| template | query template | primary | memoff | shuffled arm | plain trunc | plain note | stale eval |")
    a("|---|---|---|---|---|---|---|---|")
    for tkey, v in ax["axis1"]["by_template"].items():
        m = v["modes"]
        a(f"| {tkey} | `{v['query_template']}` | {v['primary']['top1']:.4f} | "
          f"{m.get(f'{PRIMARY}[memoff]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{SHUFFLED}[learned]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PLAIN}[truncated]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PLAIN}[note]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PRIMARY}[stale_eval]', {}).get('top1', 'n/a')} |")
    a("")
    a("### axis 2 — multi-fact interference / capacity curve (K = 1, 2, 4, 8 simultaneous facts x 200)")
    a("")
    a("| K | primary acc | threshold | met | controls cleared | passed | collision rate | collision share of errors | "
      "shuffled | memoff | plain trunc | plain note | stale eval |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for K in AXIS2_KS:
        b = ax["axis2"]["by_k"][str(K)]
        m = b["modes"]
        a(f"| {K} | {b['a_acc']:.4f} | {b['threshold']} | {b['threshold_met']} | {b['all_controls_cleared']} | "
          f"{b['passed']} | {b['collision_rate']} | {b['collision_share_of_errors']} | "
          f"{m.get(f'{SHUFFLED}[learned]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PRIMARY}[memoff]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PLAIN}[truncated]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PLAIN}[note]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PRIMARY}[stale_eval]', {}).get('top1', 'n/a')} |")
    a("")
    for K in AXIS2_KS:
        axis_table(f"axis2 K={K} comparison family", ax["axis2"]["by_k"][str(K)], "K")
    a("### axis 3a — longer writer gaps (A + g filler tokens inside the 768-token writer span; 120/bucket)")
    a("")
    a("| gap g | primary acc | threshold | met | controls cleared | passed | collision rate | shuffled | memoff | plain trunc | plain note |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for g in AXIS3_GAPS:
        b = ax["axis3_gap"]["by_gap"][str(g)]
        m = b["modes"]
        a(f"| {g} | {b['a_acc']:.4f} | {b['threshold']} | {b['threshold_met']} | {b['all_controls_cleared']} | "
          f"{b['passed']} | {b['collision_rate']} | "
          f"{m.get(f'{SHUFFLED}[learned]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PRIMARY}[memoff]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PLAIN}[truncated]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PLAIN}[note]', {}).get('top1', 'n/a')} |")
    a("")
    for g in AXIS3_GAPS:
        axis_table(f"axis3_gap g={g} comparison family", ax["axis3_gap"]["by_gap"][str(g)], "gap")
    a("### axis 3b — distractor facts with the same entity / same object")
    a("")
    a("| kind | primary acc | threshold | met | controls cleared | passed | collision rate | shuffled | memoff | plain trunc | plain note | stale eval |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for kind in AXIS3_DISTRACT_KINDS:
        b = ax["axis3_distract"]["by_kind"][kind]
        m = b["modes"]
        a(f"| {kind} | {b['a_acc']:.4f} | {b['threshold']} | {b['threshold_met']} | {b['all_controls_cleared']} | "
          f"{b['passed']} | {b['collision_rate']} | "
          f"{m.get(f'{SHUFFLED}[learned]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PRIMARY}[memoff]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PLAIN}[truncated]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PLAIN}[note]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PRIMARY}[stale_eval]', {}).get('top1', 'n/a')} |")
    a("")
    for kind in AXIS3_DISTRACT_KINDS:
        axis_table(f"axis3_distract {kind} comparison family", ax["axis3_distract"]["by_kind"][kind], "kind")
    a("### axis 4 — natural prose query (real val-book sentence containing the entity + frozen NAT_QUERY cue)")
    a("")
    axis_table("axis4 pooled", ax["axis4"], "natquery")
    a("## Mechanism control: widened pooled writer K=16 (`e12-cond-mem-k16`, descriptive unless K16_ONLY)")
    a("")
    a("| suite | K16 acc | K16 threshold | met | K16 controls cleared | K16 collision | K16 next-task | K16 memoff | plain trunc | plain note |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for K in AXIS2_KS:
        b = ax["axis2"]["wide_by_k"][str(K)]
        m = b.get("modes") or {}
        a(f"| axis2 K={K} | {b['a_acc']:.4f} | {b['threshold']} | {b['threshold_met']} | {b['all_controls_cleared']} | {b['collision_rate']} | "
          f"{m.get(f'{WIDE}[shuffled_eval]', {}).get('top1', 'n/a')} | {m.get(f'{WIDE}[memoff]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PLAIN}[truncated]', {}).get('top1', 'n/a')} | {m.get(f'{PLAIN}[note]', {}).get('top1', 'n/a')} |")
    for kind in AXIS3_DISTRACT_KINDS:
        b = ax["axis3_distract"]["wide_by_kind"][kind]
        m = b.get("modes") or {}
        a(f"| {kind} | {b['a_acc']:.4f} | {b['threshold']} | {b['threshold_met']} | {b['all_controls_cleared']} | {b['collision_rate']} | "
          f"{m.get(f'{WIDE}[shuffled_eval]', {}).get('top1', 'n/a')} | {m.get(f'{WIDE}[memoff]', {}).get('top1', 'n/a')} | "
          f"{m.get(f'{PLAIN}[truncated]', {}).get('top1', 'n/a')} | {m.get(f'{PLAIN}[note]', {}).get('top1', 'n/a')} |")
    a(f"- wide flags: capacity_ok {rd.get('wide_capacity_ok')}, binding_ok {rd.get('wide_binding_ok')}, controls_ok {rd.get('wide_controls_ok')}, language_clean {rd.get('wide_language_clean')}, wide_repair_ok {rd.get('wide_repair_ok')}")
    a(f"- primary capacity_ok {rd.get('capacity_ok')}, binding_ok {rd.get('binding_ok')}, single_fact_ok {rd.get('single_fact_ok')}")
    a("")
    a("## Language-health guard (frozen 8k ruler v1, standard plain path)")
    a("")
    lh = res["language_health"]["lm_family"]
    a("| comparison | bpb arm | bpb ref | diff | CI | NI cleared | harm |")
    a("|---|---|---|---|---|---|---|")
    for k, rec in lh["comparisons"].items():
        a(f"| {k} | {rec['bpb_a']:.5f} | {rec['bpb_b']:.5f} | {rec['mean_diff_bpb']:+.5f} | "
          f"{rec['ci_block_bootstrap']} | {rec['cleared_non_inferior']} | {rec['harm']} |")
    a("")
    a("| no-harm family | " + " | ".join(ARMS) + " |")
    a("|---|" + "---|" * len(ARMS))
    for fam in NO_HARM_FAMILIES:
        cells = []
        for arm in ARMS:
            r = res["no_harm_families"]["families"][fam][arm]
            pt = r["top1"]
            cells.append(f"{pt['a_acc']:.4f} vs {pt['b_acc']:.4f} (p_H {r['holm_adjusted_p']}, harm {r['harm']})")
        a(f"| {fam} | " + " | ".join(cells) + " |")
    a("")
    a(f"- language_ok: **{res['language_health']['language_ok']}**; retention_ok {res['language_health']['retention_ok']}; "
      f"memoff_parity_ok {res['language_health']['memoff_parity_ok']}; harm arms {res['language_health']['no_harm_harm_arms']}")
    a(f"- retention guard: {res['retention_guard']}")
    a(f"- @memoff parity: {res['memoff_parity']}")
    st = res.get("forced_memory_stress")
    if st:
        a(f"- forced-memory stress (`{PRIMARY}@forced_mem`, descriptive): lm_block diff "
          f"{st['lm_block_forced_vs_standard']['mean_diff_bpb']:+.5f} BPB "
          f"CI {st['lm_block_forced_vs_standard']['ci']}; harms language "
          f"**{st['forced_memory_stress_harms_language']}**")
    a("")
    a("## Secondary recall_far (Holm m=3; floor 5%)")
    a("")
    for k, rec in res["recall_family_secondary"]["comparisons"].items():
        if rec.get("top1"):
            pt = rec["top1"]
            a(f"- {k}: {pt['a_acc']:.4f} vs {pt['b_acc']:.4f} (diff {pt['diff_pp']:+.2f} pp, CI "
              f"{pt['cluster_bootstrap_pooled_ci_pp']}, p_H {rec['holm_adjusted_p']}, cleared {rec['cleared_gain']}, harm {rec['harm']})")
        else:
            a(f"- {k}: point only {rec['point_only']}")
    a("")
    a("## Reading")
    a("")
    a(f"- reading: **`{res['reading']}`**")
    md = res.get("mechanical_full_rule_reading")
    if md:
        a(f"- mechanical full-rule label: `{md['reading']}` (failed_axes {md['failed_axes']})")
    a(f"- detail: audit_ok {rd['audit_ok']}, anchor_ok {rd['anchor_ok']} (top-1 {rd['anchor_top1']}), "
      f"lang_harm {rd['lang_harm']}, lang_ok {rd['lang_ok']}")
    a(f"- primary axis accuracies: {rd['primary_axis_accs']}")
    a(f"- axis thresholds met: {rd['axis_threshold_met']}")
    a(f"- axis controls cleared: {rd['axis_controls_cleared']}")
    a(f"- axis collision bars: {rd['axis_collision']}")
    a("")
    a("## Honesty notes (pre-registered)")
    a("")
    a("- single-seed PILOT at seed 20261227; independent-seed replication is required before any 16k/6L port decision; no 6L/8k port work was done.")
    a("- the K=8 backbone/mem_pos/bank init stream is bitwise identical to E10b/E10c/E11 (interface-unchanged proof: E12 primary at seed 20261226 == E11 init digest 5a28d198...; at seed 20261227 == 5f32883d...); only the write rule for multi-fact writer inputs is new.")
    a("- E12 training mix: slot 0 single possessive, slot 1 natural sentence, slot 2 = 5-way cycle multi K=2/4/8 + distract_entity + distract_object, slot 3 training-only varied templates, slot 4 writer gap 64/192/448; evaluation suites are the FROZEN E11 suites (read-only); the frozen E10b 600-task suite is the in-distribution anchor; read-only E10 refs remain the language-health comparators.")
    a("- slot-resolved writer: single-segment inputs keep the exact E11 pooled write; multi-fact inputs (K>=2 fact sentences, explicit boundaries from the task construction) write fact j into slot j (token j of the bank write of fact sentence j; absent slots zero); the wide control pools the whole writer input into K=16 tokens.")
    a("- forced-memory stress is descriptive: if standard conditional eval is clean but forced memory harms, the interface is safe only when query-gated.")
    return "\n".join(L) + "\n"


# ===================================================================== shared interface / taskbed checks
def _enc_cached(text: str):
    return tuple(int(x) for x in e10._enc(text))


def _enc_cached_list(text: str):
    return list(_enc_cached(text))


_ENC_LRU = {}


def _enc_fast(text: str):
    v = _ENC_LRU.get(text)
    if v is None:
        v = [int(x) for x in e10._enc(text)]
        if len(_ENC_LRU) < 400000:
            _ENC_LRU[text] = v
    return list(v)


_HELDOUT_SH = {}


def _heldout_shingles():
    if "sh" not in _HELDOUT_SH:
        _HELDOUT_SH["sh"] = p8.heldout_shingles()
    return _HELDOUT_SH["sh"]


def _shingle_hit2(seq) -> bool:
    sh = _heldout_shingles()
    return e10._seq_hits(sh, [int(x) for x in seq])


def _interface_checks(tiny=True):
    """Deterministic CPU checks of the E12 interface invariants and writer contract."""
    dev = torch.device("cpu")
    checks = {}
    probs = []

    def chk(name, cond, detail=None):
        ok = bool(cond)
        checks[name] = {"ok": ok, "detail": detail}
        if not ok:
            probs.append(name)
        return ok

    # constants
    chk("constants", K_TOKENS == 8 and K_TOKENS_WIDE == 16 and BANK_RANK == 64 and
        BANK_MAX_POS == 64 and BANK_ADDED_PARAMS == 227840 and MEM_POS_PARAMS == 3072 and
        ADDED_PARAMS == 230912 and TOTAL_PARAMS == 7017728 and PLAIN_PARAMS == 6786816 and
        WIDE_BANK_ADDED_PARAMS == 430592 and WIDE_MEM_POS_PARAMS == 6144 and
        WIDE_ADDED_PARAMS == 436736 and WIDE_TOTAL_PARAMS == 7223552 and LAM_FACT == 0.01 and
        N_FACT_SLOTS == 5 and MULTI_TRAIN_K == (2, 4, 8) and len(SLOT2_KINDS) == 5 and
        TRAIN_GAPS == (64, 192, 448) and BUDGETS[FAST]["steps"] == 300 and
        BUDGETS[FULL]["steps"] == 34179 and BUDGETS[FULL]["tokens_total"] == 139997184 and
        SEED == 20261227 and DATA_SEED == 20261224 and PLAN_SEED == 20261228 and
        SUITE_SEED == 20261229 and len(ARMS) == 4 and len(ARMS) <= 4,
        {"total_k8": TOTAL_PARAMS, "total_wide": WIDE_TOTAL_PARAMS, "plain": PLAIN_PARAMS,
         "arms": list(ARMS)})
    # param counts analytic vs spec + tiny built
    cnt = {}
    for arm in ARMS:
        m, b, cfg = build_model(arm, tiny=True, seed=SEED, device=dev)
        built = int(sum(p.numel() for p in m.parameters()) +
                    (sum(p.numel() for p in b.parameters()) if b is not None else 0))
        an = analytic_param_breakdown(arm, tiny=True)["total"]
        cnt[arm] = {"built_tiny": built, "analytic_tiny": an,
                    "analytic_full": analytic_param_breakdown(arm)["total"],
                    "spec_params": ARM_SPECS[arm]["params"]}
    chk("params_analytic_vs_built_tiny",
        all(v["built_tiny"] == v["analytic_tiny"] for v in cnt.values()), cnt)
    chk("params_analytic_full_vs_spec",
        all(v["analytic_full"] == v["spec_params"] for v in cnt.values()), cnt)

    # init digests
    dig = {}
    for arm in (PRIMARY, SHUFFLED, WIDE):
        m, b, _ = build_model(arm, tiny=False, seed=SEED, device=dev)
        dig[arm] = {"full_digest": init_digest(m, b), "backbone_digest": _backbone_digest(m)}
    m_p, b_p, _ = build_model(PLAIN, tiny=False, seed=SEED, device=dev)
    dig[PLAIN] = {"full_digest": init_digest(m_p, b_p), "backbone_digest": _backbone_digest(m_p)}
    _mp_out = m2.build_model("2l-p0", seed=SEED, device=dev)
    m_plain = _mp_out[0] if isinstance(_mp_out, tuple) else _mp_out
    dig["m2_plain"] = {"full_digest": init_digest(m_plain, None),
                       "backbone_digest": _backbone_digest(m_plain)}
    m26, b26, _ = build_model(PRIMARY, tiny=False, seed=20261226, device=dev)
    dig["e12_at_20261226"] = {"full_digest": init_digest(m26, b26)}
    chk("init_slot_arms_equal", dig[PRIMARY]["full_digest"] == dig[SHUFFLED]["full_digest"],
        {"slot_mem": dig[PRIMARY]["full_digest"], "slot_shuffled": dig[SHUFFLED]["full_digest"]})
    chk("init_backbone_equal_to_plain",
        dig[PRIMARY]["backbone_digest"] == dig[WIDE]["backbone_digest"] ==
        dig["m2_plain"]["full_digest"] == dig[PLAIN]["full_digest"],
        {"slot": dig[PRIMARY]["backbone_digest"], "wide": dig[WIDE]["backbone_digest"],
         "m2_plain": dig["m2_plain"]["full_digest"], "e12_plain": dig[PLAIN]["full_digest"]})
    chk("init_e12_at_20261226_equals_e11",
        dig["e12_at_20261226"]["full_digest"] == E11_INIT_DIGEST_20261226,
        {"e12_at_20261226": dig["e12_at_20261226"]["full_digest"],
         "e11_pinned_20261226": E11_INIT_DIGEST_20261226})
    chk("init_pins",
        dig[PRIMARY]["full_digest"] == E12_INIT_DIGEST_20261227 and
        dig[WIDE]["full_digest"] == E12_WIDE_INIT_DIGEST_20261227 and
        dig["m2_plain"]["full_digest"] == M2_PLAIN_INIT_DIGEST_20261227,
        {"e12_seed20261227": dig[PRIMARY]["full_digest"], "wide_seed20261227": dig[WIDE]["full_digest"],
         "pinned_e12": E12_INIT_DIGEST_20261227, "pinned_wide": E12_WIDE_INIT_DIGEST_20261227,
         "m2_plain_seed20261227": dig["m2_plain"]["full_digest"],
         "pinned_m2": M2_PLAIN_INIT_DIGEST_20261227})
    # interface-unchanged proof vs the read-only E11 parent module (same seed 20261227)
    try:
        import plastic_8k_2l_e11 as _e11mod
        me, be, _ = _e11mod.build_model(_e11mod.PRIMARY, tiny=False, seed=SEED, device=dev)
        d_e11 = init_digest(me, be)
        chk("init_equals_e11_module_at_seed", d_e11 == dig[PRIMARY]["full_digest"],
            {"e11_module": d_e11, "e12": dig[PRIMARY]["full_digest"]})
        del me, be
    except Exception as ex:  # pragma: no cover
        chk("init_equals_e11_module_at_seed", False, {"error": str(ex)})
    del m_p, b_p, m_plain, m26, b26

    # position fix + readout invariants (tiny PRIMARY, K=8)
    g = torch.Generator().manual_seed(0)
    m, b, cfg = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    q = torch.randint(0, VOCAB, (2, 10), generator=g)
    q[1, 6:] = 0
    ql = torch.tensor([10, 6])
    T = int(q.shape[1])
    with torch.no_grad():
        mm_ = torch.randn(2, K_TOKENS, int(cfg["d_model"]), generator=g) * 0.1
        lg_mem, st_mem = forward_with_memory_k(m, mm_, q, ql, want_attn=True)
        chk("forward_with_memory_shape", tuple(lg_mem.shape) == (2, K_TOKENS + T, VOCAB),
            {"shape": list(lg_mem.shape)})
        lg_e10c = e10c.forward_with_memory(m, mm_, q, ql, want_attn=False)
        lg_k_plain = forward_with_memory_k(m, mm_, q, ql, want_attn=False)
        d_fw = float((lg_k_plain - lg_e10c).abs().max())
        chk("forward_k8_equals_e10c_forward_bitwise", d_fw == 0.0, {"max_diff": d_fw})
        cap = {}
        h = m.blocks[0].register_forward_pre_hook(lambda mod, inp: cap.setdefault("x", inp[0].detach().clone()))
        _ = forward_with_memory_k(m, mm_, q, ql)
        h.remove()
        xin = cap["x"]
        d_mem = float((xin[:, :K_TOKENS] - (mm_ + m.mem_pos.unsqueeze(0))).abs().max())
        d_q = float((xin[:, K_TOKENS:] - (m.tok_emb(q) + m.pos_emb(torch.arange(T)).unsqueeze(0))).abs().max())
        chk("blocks_input_query_plain_positions", d_q < 1e-6, {"max_diff": d_q})
        chk("blocks_input_memory_mem_pos", d_mem < 1e-6, {"max_diff": d_mem})
        chk("no_query_token_dropped", int(xin.shape[1]) == K_TOKENS + T, {"len": int(xin.shape[1])})
        q256 = torch.randint(0, VOCAB, (1, CTX), generator=g)
        mm256 = torch.randn(1, K_TOKENS, int(cfg["d_model"]), generator=g) * 0.1
        lg256 = forward_with_memory_k(m, mm256, q256, torch.tensor([CTX]))
        chk("forward_length_ctx_boundary", tuple(lg256.shape) == (1, K_TOKENS + CTX, VOCAB),
            {"shape": list(lg256.shape)})
        m_pp = copy.deepcopy(m)
        with torch.no_grad():
            m_pp.pos_emb.weight[:K_TOKENS] += torch.randn(K_TOKENS, int(cfg["d_model"]), generator=g) * 0.5
        cap2 = {}
        h2 = m_pp.blocks[0].register_forward_pre_hook(lambda mod, inp: cap2.setdefault("x", inp[0].detach().clone()))
        _ = forward_with_memory_k(m_pp, mm_, q, ql)
        h2.remove()
        d_pos = float((cap2["x"][:, :K_TOKENS] - xin[:, :K_TOKENS]).abs().max())
        chk("posemb_rows_0_K_do_not_touch_memory", d_pos == 0.0, {"max_diff": d_pos})
        m_mp = copy.deepcopy(m)
        with torch.no_grad():
            m_mp.mem_pos += torch.randn(K_TOKENS, int(cfg["d_model"]), generator=g) * 0.5
        cap3 = {}
        h3 = m_mp.blocks[0].register_forward_pre_hook(lambda mod, inp: cap3.setdefault("x", inp[0].detach().clone()))
        _ = forward_with_memory_k(m_mp, mm_, q, ql)
        h3.remove()
        d_q2 = float((cap3["x"][:, K_TOKENS:] - xin[:, K_TOKENS:]).abs().max())
        chk("mempos_does_not_touch_query", d_q2 == 0.0, {"max_diff": d_q2})
        xq = torch.randint(1, VOCAB, (2, 12), generator=g)
        l0, _h, _s, _l = m.forward_chunk(xq, state=None)
        l1, _h, _s, _l = m_mp.forward_chunk(xq, state=None)
        d_plain = float((l0 - l1).abs().max())
        chk("mempos_does_not_touch_plain_path", d_plain == 0.0, {"max_diff": d_plain})

    # wide K=16 position fix (tiny WIDE)
    with torch.no_grad():
        mw, bw, cfgw = build_model(WIDE, tiny=True, seed=SEED, device=dev)
        if mw.use_rope if hasattr(mw, "use_rope") else False:
            pass
        mm16 = torch.randn(2, K_TOKENS_WIDE, int(cfgw["d_model"]), generator=g) * 0.1
        lg16 = forward_with_memory_k(mw, mm16, q, ql)
        chk("wide_forward_shape", tuple(lg16.shape) == (2, K_TOKENS_WIDE + T, VOCAB) and
            tuple(mw.mem_pos.shape) == (K_TOKENS_WIDE, int(cfgw["d_model"])),
            {"shape": list(lg16.shape), "mem_pos": list(mw.mem_pos.shape)})
        capw = {}
        hw = mw.blocks[0].register_forward_pre_hook(lambda mod, inp: capw.setdefault("x", inp[0].detach().clone()))
        _ = forward_with_memory_k(mw, mm16, q, ql)
        hw.remove()
        xw = capw["x"]
        d_memw = float((xw[:, :K_TOKENS_WIDE] - (mm16 + mw.mem_pos.unsqueeze(0))).abs().max())
        d_qw = float((xw[:, K_TOKENS_WIDE:] - (mw.tok_emb(q) + mw.pos_emb(torch.arange(T)).unsqueeze(0))).abs().max())
        w_ok = bool(d_memw < 1e-6 and d_qw < 1e-6 and int(xw.shape[1]) == K_TOKENS_WIDE + T)
        chk("wide_blocks_input_positions", w_ok, {"d_mem": d_memw, "d_q": d_qw})
        mw_pp = copy.deepcopy(mw)
        mw_pp.pos_emb.weight[:K_TOKENS_WIDE] += torch.randn(K_TOKENS_WIDE, int(cfgw["d_model"]), generator=g) * 0.5
        capw2 = {}
        hw2 = mw_pp.blocks[0].register_forward_pre_hook(lambda mod, inp: capw2.setdefault("x", inp[0].detach().clone()))
        _ = forward_with_memory_k(mw_pp, mm16, q, ql)
        hw2.remove()
        chk("wide_posemb_rows_do_not_touch_memory",
            float((capw2["x"][:, :K_TOKENS_WIDE] - xw[:, :K_TOKENS_WIDE]).abs().max()) == 0.0)
        mw_mp = copy.deepcopy(mw)
        mw_mp.mem_pos += torch.randn(K_TOKENS_WIDE, int(cfgw["d_model"]), generator=g) * 0.5
        xq2 = torch.randint(1, VOCAB, (2, 12), generator=g)
        l0w, _1w, _2w, _3w = mw.forward_chunk(xq2, state=None)
        l1w, _1w, _2w, _3w = mw_mp.forward_chunk(xq2, state=None)
        chk("wide_mempos_does_not_touch_plain_path",
            float((l0w - l1w).abs().max()) == 0.0)

    # writer invariant checks (slot-resolved vs pooled, E11 single-fact equivalence)
    with torch.no_grad():
        m, b, cfg = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
        d = int(cfg["d_model"])
        seg_single = [4, 5, 6, 7, 8, 9]
        segs33 = [[4, 5, 6], [7, 8, 9, 10], [11, 12]]
        segs8 = [[3, 4, 5, 6, 7], [8, 9, 10], [11, 12, 13, 14], [15, 16],
                 [17, 18, 19], [20, 21], [22, 23, 24, 25], [26, 27, 28]]
        seg_lists = [[seg_single], segs33, segs8]
        mem = write_memory_slot(m, b, seg_lists)
        pooled0 = b.write(*_a_embeddings(m, [seg_single]))
        single_ok = torch.equal(mem[0], pooled0[0].float())
        s0 = b.write(*_a_embeddings(m, [segs33[0]]))[0, 0]
        s1 = b.write(*_a_embeddings(m, [segs33[1]]))[0, 1]
        s2 = b.write(*_a_embeddings(m, [segs33[2]]))[0, 2]
        d_slots = max(float((mem[1, j] - sj.float()).abs().max())
                      for j, sj in enumerate((s0, s1, s2)))
        slots_ok = bool(d_slots < 1e-6 and float(mem[1, 3:].abs().max()) == 0.0)
        filled = all(float(mem[2, j].abs().max()) > 0.0 for j in range(8))
        chk("slot_writer_single_segment_equals_pooled", single_ok,
            {"max_diff": float((mem[0] - pooled0[0].float()).abs().max())})
        chk("slot_writer_fact_j_into_slot_j_and_absent_zero", slots_ok,
            {"max_batched_slot_diff": d_slots})
        chk("slot_writer_k8_fills_all_8_slots", filled)
        mw, bw, cfgw = build_model(WIDE, tiny=True, seed=SEED, device=dev)
        wids = [[4, 5, 6, 7, 8], [9, 10, 11, 12]]
        memw = write_memory_arm(mw, bw, WIDE,
                                [[w] for w in wids], wids)
        poolw = bw.write(*_a_embeddings(mw, wids))
        chk("pooled_k16_writer_shape_and_equals_bank", tuple(memw.shape) == (2, 16, d) and
            torch.equal(memw, poolw.float()), {"shape": list(memw.shape)})
    # gradient through slot writer
    m, b, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    mem = write_memory_slot(m, b, [[[4, 5, 6], [7, 8, 9]]])
    loss = mem.pow(2).sum()
    loss.backward()
    gbank = max((float(p.grad.abs().max()) if p.grad is not None else 0.0) for p in b.parameters())
    chk("slot_writer_bank_grad_nonzero", gbank > 0.0, {"bank_grad_max": gbank})
    m.zero_grad(set_to_none=True); b.zero_grad(set_to_none=True)

    # routing parity: CE_ntp of e12_step_loss == e10.e10_step_loss(kind='plain') CE_ntp (bitwise)
    win = p8.load_windows()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    boundaries = _read_json(p8.BOUNDARIES_PATH)["boundaries"]
    book_start = {int(x["book_id"]): int(x["tok_start"]) for x in boundaries}
    g2 = torch.Generator().manual_seed(1)
    tasks5 = []
    for j in range(N_FACT_SLOTS):
        wid = torch.randint(0, 100, (int(torch.randint(4, 12, (1,), generator=g2)),)).tolist()
        if j == 2:
            segs = [torch.randint(0, 100, (6,), generator=g2).tolist() for _ in range(3)]
            wid = [x for s_ in segs for x in s_]
        else:
            segs = [list(wid)]
        tasks5.append({"slot": j, "slot_name": TRAIN_SLOT_NAMES[j], "kind": "tiny",
                       "w_ids": wid, "seg_ids": segs,
                       "q_ids": torch.randint(0, 100, (int(torch.randint(3, 8, (1,), generator=g2)),)).tolist(),
                       "cand_ids": torch.randint(0, 100, (4,), generator=g2).tolist(),
                       "answer": int(torch.randint(0, 4, (1,), generator=g2)),
                       "collision_idxs": []})
    tasks_e10 = [{"a_ids": t["w_ids"], "q_ids": t["q_ids"], "cand_ids": t["cand_ids"],
                  "answer": t["answer"]} for t in tasks5[:2]]
    m, b, cfg = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    with torch.no_grad():
        _l, info = e12_step_loss(m, b, mm, win["steps_data"][0], book_start, tasks5, dev, PRIMARY, step=0)
        _l2, info_e10 = e10.e10_step_loss(m, None, mm, win["steps_data"][0], book_start, tasks_e10,
                                          dev, "plain")
    d_ntp = abs(float(info["ce_ntp"]) - float(info_e10["ce_ntp"]))
    chk("routing_ce_ntp_equals_e10_plain_bitwise", d_ntp <= 1e-9, {"abs_diff": d_ntp})

    # gradient separation (tiny model)
    m, b, cfg = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    ps = list(m.parameters()) + list(b.parameters())
    opt = torch.optim.AdamW(ps, lr=1e-4)
    opt.zero_grad(set_to_none=True)
    _l, _i = e12_step_loss(m, b, mm, win["steps_data"][0], book_start, tasks5, dev, PRIMARY,
                           step=0, lam_ntp=1.0, lam_fact=0.0)
    _l.backward()
    g_bank = max((float(p.grad.abs().max()) if p.grad is not None else 0.0) for p in b.parameters())
    g_mempos = float(m.mem_pos.grad.abs().max()) if m.mem_pos.grad is not None else 0.0
    g_back = [float(p.grad.abs().max()) for n_, p in m.named_parameters()
              if p.grad is not None and n_ != "mem_pos"]
    chk("ce_ntp_only_no_bank_mempos_grad", g_bank == 0.0 and g_mempos == 0.0,
        {"bank_grad_max": g_bank, "mempos_grad_max": g_mempos})
    chk("ce_ntp_only_backbone_grad_nonzero", max(g_back) > 0.0, {"max_backbone_grad": max(g_back)})
    opt.zero_grad(set_to_none=True)
    m.zero_grad(set_to_none=True); b.zero_grad(set_to_none=True)
    _l, _i = e12_step_loss(m, b, mm, win["steps_data"][0], book_start, tasks5, dev, PRIMARY,
                           step=0, lam_ntp=0.0, lam_fact=1.0)
    _l.backward()
    g_bank = max((float(p.grad.abs().max()) if p.grad is not None else 0.0) for p in b.parameters())
    g_mempos = float(m.mem_pos.grad.abs().max()) if m.mem_pos.grad is not None else 0.0
    g_back = max((float(p.grad.abs().max()) if p.grad is not None else 0.0)
                 for n_, p in m.named_parameters() if n_ != "mem_pos")
    used = set()
    for t in tasks5:
        used.update(t["q_ids"])
        used.update(t["cand_ids"])
    emb_g = m.tok_emb.weight.grad
    leak = 0.0
    if emb_g is not None:
        mask = torch.ones(VOCAB, dtype=torch.bool)
        mask[list(used)] = False
        leak = float(emb_g[mask].abs().max())
    chk("ce_fact_only_bank_mempos_backbone_grad_nonzero", g_bank > 0.0 and g_mempos > 0.0 and g_back > 0.0,
        {"bank": g_bank, "mem_pos": g_mempos, "backbone": g_back})
    chk("ce_fact_only_tok_emb_rows_detached_except_query_candidates", leak == 0.0,
        {"max_grad_row_not_in_query_or_candidates": leak})

    # shuffled semantics: SHUFFLED on tasks == PRIMARY on (w_ids AND seg_ids)-rotated tasks
    m, b, cfg = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    tasks5_rot = [dict(t, w_ids=tasks5[(j + 1) % N_FACT_SLOTS]["w_ids"],
                       seg_ids=tasks5[(j + 1) % N_FACT_SLOTS]["seg_ids"])
                  for j, t in enumerate(tasks5)]
    with torch.no_grad():
        l_sh, i_sh = e12_step_loss(m, b, mm, win["steps_data"][0], book_start, tasks5, dev, SHUFFLED, step=0)
        l_ro, i_ro = e12_step_loss(m, b, mm, win["steps_data"][0], book_start, tasks5_rot, dev, PRIMARY, step=0)
        l_pr, i_pr = e12_step_loss(m, b, mm, win["steps_data"][0], book_start, tasks5, dev, PRIMARY, step=0)
    chk("shuffled_arm_equals_rotated_memory", abs(i_sh["ce_fact"] - i_ro["ce_fact"]) <= 1e-9,
        {"ce_fact_shuffled": i_sh["ce_fact"], "ce_fact_primary_rot": i_ro["ce_fact"]})
    chk("shuffled_arm_differs_from_primary", abs(i_sh["ce_fact"] - i_pr["ce_fact"]) > 1e-6,
        {"ce_fact_shuffled": i_sh["ce_fact"], "ce_fact_primary": i_pr["ce_fact"]})

    # wide arm step loss finite + memory path differs from memoff
    mw, bw, _ = build_model(WIDE, tiny=True, seed=SEED, device=dev)
    with torch.no_grad():
        lw, iw = e12_step_loss(mw, bw, mm, win["steps_data"][0], book_start, tasks5, dev, WIDE,
                               step=0, want_diag=True)
    chk("wide_step_finite", math.isfinite(float(lw)) and iw["mem_norm"] > 0.0,
        {"loss": float(lw), "mem_norm": iw["mem_norm"]})

    # eval-mode consistency (tiny model, 5 synthetic eval tasks incl. one multi-segment task)
    evtasks = []
    for j, t in enumerate(tasks5):
        evtasks.append({"id": f"tiny-{j}", "suite": "tiny", "kind": "tiny",
                        "cluster": str(j), "book": str(j), "template": "tiny", "K": (3 if j == 2 else 1),
                        "gap": 0, "w_ids": t["w_ids"], "seg_ids": t["seg_ids"], "q_ids": t["q_ids"],
                        "b_ids": [0] * 256,
                        "cand_ids": t["cand_ids"], "cand_words": ["a", "b", "c", "d"],
                        "answer": t["answer"], "gold": "a", "gold_i": 0,
                        "notes_text": "note text", "query_text": "query text",
                        "collision_idxs": ([1] if j % 2 == 0 else []),
                        "stale_w_ids": (t["w_ids"] if j % 2 == 1 else None)})
    m1, b1, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    m2_, b2, _ = build_model(SHUFFLED, tiny=True, seed=SEED, device=dev)
    m2_.load_state_dict(m1.state_dict()); b2.load_state_dict(b1.state_dict())
    mw_, bw_, _ = build_model(WIDE, tiny=True, seed=SEED, device=dev)
    with torch.no_grad():
        ev_mem = _eval_suite(m1, b1, evtasks, "memory", PRIMARY, dev, amp=False)
        ev_mo = _eval_suite(m1, b1, evtasks, "memoff", PRIMARY, dev, amp=False)
        ev_sh = _eval_suite(m1, b1, evtasks, "shuffled_eval", PRIMARY, dev, amp=False)
        ev_lr = _eval_suite(m2_, b2, evtasks, "learned", SHUFFLED, dev, amp=False)
        ev_st = _eval_suite(m1, b1, evtasks, "stale_eval", PRIMARY, dev, amp=False)
        ev_tr = _eval_suite(m1, b1, evtasks, "truncated", PLAIN, dev, amp=False)
        ev_no = _eval_suite(m1, b1, evtasks, "note", PLAIN, dev, amp=False)
        ev_wm = _eval_suite(mw_, bw_, evtasks, "memory", WIDE, dev, amp=False)
        ev_wmo = _eval_suite(mw_, bw_, evtasks, "memoff", WIDE, dev, amp=False)
        ev_wsh = _eval_suite(mw_, bw_, evtasks, "shuffled_eval", WIDE, dev, amp=False)
    chk("eval_rows_complete", all(len(x["rows"]) == len(evtasks) for x in
                                  (ev_mem, ev_mo, ev_sh, ev_lr, ev_st, ev_tr, ev_no,
                                   ev_wm, ev_wmo, ev_wsh)), {"n": len(evtasks)})
    chk("eval_shuffled_equals_learned_rows",
        [r["correct"] for r in ev_sh["rows"]] == [r["correct"] for r in ev_lr["rows"]] and
        [r["pred"] for r in ev_sh["rows"]] == [r["pred"] for r in ev_lr["rows"]],
        {"shuffled_eval": [r["pred"] for r in ev_sh["rows"]],
         "learned": [r["pred"] for r in ev_lr["rows"]]})
    chk("eval_stale_uses_in_context_when_present",
        [r["stale_kind"] for r in ev_st["rows"]] ==
        ["in_context_stale_fact" if t.get("stale_w_ids") is not None else "next_task" for t in evtasks],
        {"stale_kinds": [r["stale_kind"] for r in ev_st["rows"]]})
    chk("eval_collision_flags",
        all(r["is_collision"] == int(int(r["pred"]) in set(r["collision_idxs"]))
            for r in ev_mem["rows"]),
        {"collisions": [r["is_collision"] for r in ev_mem["rows"]]})
    with torch.no_grad():
        Q, qlens = _pad_q([t["q_ids"] for t in evtasks], dev)
        cands = torch.tensor([t["cand_ids"] for t in evtasks], dtype=torch.long)
        cl = plain_query_logits(m1, Q, qlens).gather(1, cands)
        preds = cl.argmax(-1).tolist()
    chk("eval_memoff_equals_plain_query", preds == [r["pred"] for r in ev_mo["rows"]],
        {"plain": preds, "memoff": [r["pred"] for r in ev_mo["rows"]]})
    chk("eval_memory_differs_from_memoff",
        [r["pred"] for r in ev_mem["rows"]] != preds or
        abs(ev_mem["summary"]["mean_nll_cand"] - ev_mo["summary"]["mean_nll_cand"]) > 0,
        {"mem_nll": ev_mem["summary"]["mean_nll_cand"],
         "memoff_nll": ev_mo["summary"]["mean_nll_cand"]})
    # slot vs pooled memory path must differ on the multi-segment task
    chk("eval_slot_writer_engages",
        abs(ev_mem["summary"]["mean_nll_cand"] - ev_wm["summary"]["mean_nll_cand"]) > 0.0 or
        [r["pred"] for r in ev_mem["rows"]] != [r["pred"] for r in ev_wm["rows"]],
        {"slot_nll": ev_mem["summary"]["mean_nll_cand"],
         "wide_nll": ev_wm["summary"]["mean_nll_cand"]})

    # reading function unit checks
    ok_thr = {k: True for k in ("axis1", "axis2", "axis3_gap", "axis3_distract", "axis4")}
    ok_clr = dict(ok_thr)
    ok_col = {"axis2_k8": True, "distract": True}
    r1 = e12_reading(False, True, True, ok_thr, ok_clr, ok_col, False)
    r2 = e12_reading(True, True, True, ok_thr, ok_clr, ok_col, False)
    r3 = e12_reading(False, False, True, ok_thr, ok_clr, ok_col, False)
    r4 = e12_reading(False, True, False, ok_thr, ok_clr, ok_col, False)
    r5 = e12_reading(False, True, True, ok_thr, ok_clr,
                     {"axis2_k8": True, "distract": False}, False)
    r6 = e12_reading(False, True, True, dict(ok_thr, axis2=False), ok_clr, ok_col, True)
    r7 = e12_reading(False, True, True, dict(ok_thr, axis2=False), ok_clr, ok_col, False)
    r8 = e12_reading(False, True, True, ok_thr, dict(ok_clr, axis4=False), ok_col, False)
    chk("reading_rules",
        r1["reading"] == READ_GENERALIZES and r2["reading"] == READ_LANG_HARM and
        r3["reading"] == READ_ANCHOR_FAILED and r4["reading"] == READ_SINGLEFACT_REGRESSION and
        r5["reading"] == READ_BINDING_FAILED and r6["reading"] == READ_K16_ONLY and
        r7["reading"] == READ_SLOT_MEM_FAILED and r8["reading"] == READ_UNCLEARED,
        {k: r["reading"] for k, r in zip(("r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"),
                                         (r1, r2, r3, r4, r5, r6, r7, r8))})
    return checks, probs


def _segment_checks(suites):
    """E12 segment contract on the frozen E11 suites (seg_ids from explicit fact boundaries)."""
    checks = {}
    probs = []

    def chk(name, cond, detail=None):
        ok = bool(cond)
        checks[name] = {"ok": ok, "detail": detail}
        if not ok:
            probs.append(name)
        return ok

    n_multi = n_seg = max_seg_len = 0
    bad = []
    for s in SUITES_E11:
        for t in suites[s]:
            segs = t.get("seg_ids")
            meta = t.get("meta") or {}
            pairs = meta.get("pairs") or []
            values = meta.get("values") or []
            if segs is None:
                bad.append(t["id"]); continue
            if len(pairs) >= 2:
                n_multi += 1
                n_seg += len(segs)
                facts = [T_FACT_POSS.format(name=nm, obj=ob, gold=PLACE_POOL[int(v)])
                         for (nm, ob), v in zip(pairs, values)]
                if len(segs) != len(pairs) or any(len(x) == 0 or len(x) > MAX_SEG_TOKENS for x in segs):
                    bad.append(t["id"]); continue
                if " ".join(facts) != t.get("notes_text"):
                    bad.append(t["id"]); continue
                if any([int(x) for x in seg] != _enc(f) for seg, f in zip(segs, facts)):
                    bad.append(t["id"]); continue
                max_seg_len = max(max_seg_len, max(len(x) for x in segs))
            else:
                if segs != [list(t["w_ids"])]:
                    bad.append(t["id"])
    chk("suite_segments_valid", not bad, {"bad": bad[:8], "n_multi_tasks": n_multi,
                                          "n_segments": n_seg, "max_seg_len": max_seg_len})
    ax2_multi = sum(1 for t in suites[SUITE_AXIS2] if len(t["seg_ids"]) >= 2)
    dist_multi = sum(1 for t in suites[SUITE_AXIS3_DISTRACT] if len(t["seg_ids"]) == 2)
    chk("suite_segment_counts",
        ax2_multi == 600 and dist_multi == 400 and n_multi == 1000,
        {"axis2_multi": ax2_multi, "distract_multi": dist_multi, "total": n_multi})
    return checks, probs, {"n_multi_tasks": n_multi, "n_segments": n_seg,
                           "max_seg_len": max_seg_len}


def _suite_checks(suites):
    checks = {}
    probs = []

    def chk(name, cond, detail=None):
        ok = bool(cond)
        checks[name] = {"ok": ok, "detail": detail}
        if not ok:
            probs.append(name)
        return ok

    stats = {s: suite_stats(suites[s]) for s in suites}
    chk("suite_counts", all(stats[s]["n"] == SUITE_N[s] for s in SUITES_E11),
        {s: stats[s]["n"] for s in SUITES_E11})
    chk("suite_structural", all(stats[s]["structural_bad"] == 0 for s in SUITES_E11),
        {s: stats[s]["structural_bad"] for s in SUITES_E11})
    # kinds / K / gap / template distributions
    ax1 = suites[SUITE_AXIS1]
    chk("axis1_templates",
        sorted({t["template"] for t in ax1}) == sorted(f"H{h}" for h in range(8)),
        {"templates": sorted({t["template"] for t in ax1})})
    bad_tpl = [t["id"] for t in ax1 if HELDOUT_QUERY[int(t["template"][1:])] != t["meta"]["query_template"]]
    chk("axis1_template_match_meta", not bad_tpl, {"bad": bad_tpl[:5]})
    chk("axis1_template_disjoint_from_train",
        all(t["query_text"] not in TRAIN_QUERY_TEMPLATE_SET and
            t["meta"]["query_template"] not in TRAIN_QUERY_TEMPLATE_SET for t in ax1),
        {"n_heldout_templates": len(HELDOUT_QUERY)})
    ax2 = suites[SUITE_AXIS2]
    ax2_ok = True
    ax2_bad = []
    for t in ax2:
        K = int(t["meta"]["K"])
        pairs = [tuple(x) for x in t["meta"]["pairs"]]
        vals = [int(x) for x in t["meta"]["values"]]
        if not (len(pairs) == K and len(set(pairs)) == K and len(set(vals)) == K):
            ax2_ok = False; ax2_bad.append(t["id"]); continue
        if len(set(t["cand_words"])) != 4:
            ax2_ok = False; ax2_bad.append(t["id"])
        if t["gold"] != t["cand_words"][t["answer"]]:
            ax2_ok = False; ax2_bad.append(t["id"])
        if len(t["collision_idxs"]) != min(3, K - 1):
            ax2_ok = False; ax2_bad.append(t["id"])
        if t["collision_idxs"] and t["answer"] in t["collision_idxs"]:
            ax2_ok = False; ax2_bad.append(t["id"])
    chk("axis2_multifact_structure", ax2_ok, {"bad": ax2_bad[:5]})
    chk("axis2_k_counts",
        {k: sum(1 for t in ax2 if t["K"] == k) for k in AXIS2_KS} == {k: AXIS2_PER_K for k in AXIS2_KS},
        {str(k): sum(1 for t in ax2 if t["K"] == k) for k in AXIS2_KS})
    g3 = suites[SUITE_AXIS3_GAP]
    g3_ok = True
    g3_bad = []
    for t in g3:
        g = int(t["gap"])
        if g not in AXIS3_GAPS or len(t["w_ids"]) > WRITER_SPAN or len(t["w_ids"]) != int(t["meta"]["A_len"]) + g:
            g3_ok = False; g3_bad.append(t["id"])
        if int(t["meta"]["writer_len"]) != len(t["w_ids"]):
            g3_ok = False; g3_bad.append(t["id"])
    chk("axis3_gap_structure", g3_ok, {"bad": g3_bad[:5],
                                       "max_writer_len": max(len(t["w_ids"]) for t in g3)})
    chk("axis3_gap_counts",
        {g: sum(1 for t in g3 if t["gap"] == g) for g in AXIS3_GAPS} == {g: AXIS3_PER_GAP for g in AXIS3_GAPS},
        {str(g): sum(1 for t in g3 if t["gap"] == g) for g in AXIS3_GAPS})
    d3 = suites[SUITE_AXIS3_DISTRACT]
    d3_ok = True
    d3_bad = []
    for t in d3:
        ps = t["meta"]["pairs"]
        if t["kind"] == "distract_entity":
            ok = ps[0][0] == ps[1][0] and ps[0][1] != ps[1][1]
        else:
            ok = ps[0][1] == ps[1][1] and ps[0][0] != ps[1][0]
        if not ok or len(t["collision_idxs"]) != 1 or t["stale_w_ids"] is None:
            d3_ok = False; d3_bad.append(t["id"])
    chk("axis3_distract_structure", d3_ok, {"bad": d3_bad[:5]})
    chk("axis3_distract_counts",
        {k: sum(1 for t in d3 if t["kind"] == k) for k in AXIS3_DISTRACT_KINDS} ==
        {k: AXIS3_DISTRACT_PER_KIND for k in AXIS3_DISTRACT_KINDS},
        {k: sum(1 for t in d3 if t["kind"] == k) for k in AXIS3_DISTRACT_KINDS})
    ax4 = suites[SUITE_AXIS4]
    ax4_ok = True
    ax4_bad = []
    place_set = set(PLACE_POOL)
    for t in ax4:
        q = t["query_text"]
        if not q.endswith(NATQUERY_SUFFIX) or t["meta"]["suffix"] != NATQUERY_SUFFIX:
            ax4_ok = False; ax4_bad.append(t["id"])
        words = [w.lower() for w in re.findall(r"[A-Za-z]+", t["meta"]["prose_sentence"])]
        if any(w in place_set for w in words):
            ax4_ok = False; ax4_bad.append(t["id"])
        if t["meta"]["obj"] not in TEST_OBJECTS:
            ax4_ok = False; ax4_bad.append(t["id"])
        if t["gold"] in q.split():
            ax4_ok = False; ax4_bad.append(t["id"])
    chk("axis4_natquery_structure", ax4_ok, {"bad": ax4_bad[:5]})
    # entity disjointness for the synthetic suites
    ent_bad = []
    for s in (SUITE_AXIS1, SUITE_AXIS2, SUITE_AXIS3_GAP, SUITE_AXIS3_DISTRACT):
        for t in suites[s]:
            if s == SUITE_AXIS2:
                ns = {p[0] for p in t["meta"]["pairs"]}; os_ = {p[1] for p in t["meta"]["pairs"]}
            elif s == SUITE_AXIS3_DISTRACT:
                ns = {p[0] for p in t["meta"]["pairs"]}; os_ = {p[1] for p in t["meta"]["pairs"]}
            else:
                ns = {t["meta"]["name"]}; os_ = {t["meta"]["obj"]}
            if not ns <= set(TEST_NAMES) or not os_ <= set(TEST_OBJECTS):
                ent_bad.append(t["id"])
    chk("synthetic_suites_use_heldout_test_entities", not ent_bad, {"bad": ent_bad[:5]})
    chk("eval_entities_disjoint_from_train",
        not (set(TEST_NAMES) & set(TRAIN_NAMES)) and not (set(TEST_OBJECTS) & set(TRAIN_OBJECTS)),
        {"test_names": TEST_NAMES, "test_objects": TEST_OBJECTS})
    # no train-varied template string appears in any eval task text
    var_bad = []
    for s in SUITES_E11:
        for t in suites[s]:
            txt = f"{t.get('notes_text','')} {t.get('query_text','')}"
            for f, q in TRAIN_VARIED:
                key = f.split("{")[0].strip()
                if key and key in txt and len(key) > 8:
                    var_bad.append(t["id"])
                    break
    chk("eval_tasks_do_not_use_train_varied_templates", not var_bad, {"bad": var_bad[:5]})
    return checks, probs, stats


# ===================================================================== sanity
def sanity_cmd(args=None):
    t0 = time.time()
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    out = {"schema": "plastic_8k_2l_e12_sanity_v1", "created_utc": now_utc(), "card_e12": CARD,
           "checks": {}}
    checks, probs = _interface_checks(tiny=True)
    out["checks"].update(checks)
    probs = list(probs)
    if all(SUITE_FILE[s].exists() for s in SUITES_E11):
        suites = {s: load_e12_suite(s) for s in SUITES_E11}
        sc_, sp_, stats = _suite_checks(suites)
        out["checks"].update(sc_)
        segc, segp, segstats = _segment_checks(suites)
        out["checks"].update(segc)
        out["segment_stats"] = segstats
        out["suite_stats"] = stats
        out["suites_present"] = True
        probs.extend(sp_)
        probs.extend(segp)
    else:
        out["suites_present"] = False
    out["problems"] = probs
    out["all_ok"] = len(probs) == 0
    out["elapsed_s"] = round(time.time() - t0, 1)
    SANITY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SANITY_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    n_ok = sum(1 for v in out["checks"].values() if v["ok"])
    print(f"[e12-sanity] {n_ok}/{len(out['checks'])} checks ok; all_ok={out['all_ok']} "
          f"problems={probs} ({out['elapsed_s']}s) wrote {SANITY_PATH}", flush=True)
    if probs:
        sys.exit(1)
    return out


# ===================================================================== leakage audit
def leakage_cmd(args=None):
    """16-token shingle + structural leakage audit of the E12 plan and frozen E11 suites."""
    t0 = time.time()
    sh = _heldout_shingles()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    plan = load_e12_plan()
    steps = int(plan["steps"])
    n_train = hit_train = tail_hits = gap_bad = cand_in_filler = 0
    multi_bad = seg_bad = 0
    writer_len_bad = 0
    for s in range(steps):
        streams = plan_stream_for_step(plan, s, mm=mm)
        ts = e12_tasks_for_step(plan, s, mm=mm)
        for slot, (full, a_model, b_or_win, q) in zip(TRAIN_SLOT_NAMES, streams):
            n_train += 1
            if e10._seq_hits(sh, full):
                hit_train += 1
            tail = full[-CTX:]
            t = ts[TRAIN_SLOT_NAMES.index(slot)]
            cset = set(int(c) for c in t["cand_ids"])
            if any(int(x) in cset for x in tail):
                tail_hits += 1
            if slot == SLOT_GAP:
                g = int(t["meta"]["gap"])
                if len(b_or_win) != TRAIN_GAP_WINDOW or len(t["w_ids"]) > WRITER_SPAN or \
                        len(t["w_ids"]) != len(a_model) + g:
                    writer_len_bad += 1
                if any(int(x) in cset for x in t["w_ids"][len(a_model):]):
                    cand_in_filler += 1
                if t["seg_ids"] != [list(t["w_ids"])]:
                    seg_bad += 1
            else:
                if not (len(b_or_win) + len(q) >= CTX and len(a_model) <= len(full) - CTX):
                    gap_bad += 1
                if any(int(x) in cset for x in b_or_win):
                    cand_in_filler += 1
            if slot == SLOT_MULTI:
                meta = t["meta"]
                kf = int(meta["K"])
                kind = meta["slot2_kind"]
                pairs = [tuple(x) for x in meta["pairs"]]
                vals = [int(x) for x in meta["values"]]
                ok = (kind in SLOT2_KINDS and len(set(t["cand_words"])) == 4 and
                      len(set(vals)) == kf and len(set(pairs)) == kf)
                if kind.startswith("multi_k"):
                    ok = ok and kf == MULTI_TRAIN_K[SLOT2_KINDS.index(kind)]
                elif kind == "distract_entity":
                    ok = ok and kf == 2 and pairs[0][0] == pairs[1][0] and pairs[0][1] != pairs[1][1]
                else:
                    ok = ok and kf == 2 and pairs[0][1] == pairs[1][1] and pairs[0][0] != pairs[1][0]
                if not ok:
                    multi_bad += 1
                segs = t["seg_ids"]
                facts = [T_FACT_POSS.format(name=nm, obj=ob, gold=PLACE_POOL[v])
                         for (nm, ob), v in zip(pairs, vals)]
                if len(segs) != kf or \
                        any([int(x) for x in sg] != _enc(f) for sg, f in zip(segs, facts)) or \
                        any(len(sg) == 0 or len(sg) > MAX_SEG_TOKENS for sg in segs):
                    seg_bad += 1
        if (s + 1) % 4000 == 0:
            print(f"[e12-leak] train streams {s + 1}/{steps} hits={hit_train} "
                  f"tail={tail_hits} seg_bad={seg_bad} ({time.time() - t0:.0f}s)", flush=True)
    # ---- eval suites (frozen E11): train.bin shingle overlap + structural checks
    suites = all_eval_suites()
    qa = {}
    aq_counts = {}
    n_suite = 0
    suite_heldout_hits = 0
    for s in SUITES_EVAL:
        for t in suites[s]:
            n_suite += 1
            seq = list(t["w_ids"]) + list(t["q_ids"])
            if e10._seq_hits(sh, seq):
                suite_heldout_hits += 1
            seqs = [seq]
            if len(t.get("seg_ids") or []) >= 2:
                seqs.extend([list(x) for x in t["seg_ids"]])
            for sq in seqs:
                arr = np.asarray(sq, dtype=np.uint64)
                if len(arr) >= p8.SHINGLE_K:
                    hs = p8.window_hashes(arr, p8.SHINGLE_K).tolist()
                    aq_counts[t["id"]] = aq_counts.get(t["id"], 0) + len(hs)
                    for h in hs:
                        qa.setdefault(h, []).append(t["id"])
                else:
                    aq_counts.setdefault(t["id"], 0)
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
        m_ = qs[idx] == h
        if m_.any():
            matched_vals.update(np.unique(h[m_]).tolist())
    task_matches = {}
    for hv in matched_vals:
        for tid in qa[int(hv)]:
            task_matches[tid] = task_matches.get(tid, 0) + 1
    max_frac = 0.0
    n_half = 0
    for tid, k in task_matches.items():
        tot = aq_counts.get(tid, 0)
        if tot > 0:
            frac = k / tot
            max_frac = max(max_frac, frac)
            if frac >= 0.5:
                n_half += 1
    tasks_dev, meta_dev, by_fam, tsha = p8.load_dev_tasks()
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
    # structural + segment checks on the frozen E11 suites
    sc_chk, sc_probs, sc_stats = _suite_checks({s: suites[s] for s in SUITES_E11})
    seg_chk, seg_probs, seg_stats = _segment_checks(suites)
    leak = {
        "schema": "plastic_8k_2l_e12_leakage_v1", "created_utc": now_utc(), "card_e12": CARD,
        "shingle_k": p8.SHINGLE_K, "n_heldout_shingles": int(len(sh)),
        "train_plan_steps": steps, "train_slots_per_step": N_FACT_SLOTS,
        "train_plan_streams_checked": int(n_train),
        "train_plan_streams_with_heldout_shingle": int(hit_train),
        "train_plan_tail_candidate_hits": int(tail_hits),
        "train_plan_gap_violations": int(gap_bad),
        "train_plan_writer_span_violations": int(writer_len_bad),
        "train_plan_candidate_in_filler": int(cand_in_filler),
        "train_plan_multi_structure_violations": int(multi_bad),
        "train_plan_segment_violations": int(seg_bad),
        "suite_tasks_checked": int(n_suite),
        "suite_streams_with_heldout_shingle": int(suite_heldout_hits),
        "suite_streams_with_heldout_shingle_note": "frozen E11 suites built from the val split "
            "(eval-only); the E12 train-plan streams were checked against these shingles (0 hits)",
        "suite_wq_shingles_checked": int(len(qs)),
        "suite_wq_train_bin_matching_shingles": int(len(matched_vals)),
        "suite_wq_train_bin_tasks_touched": int(len(task_matches)),
        "suite_wq_max_task_shingle_match_fraction_in_train_bin": round(float(max_frac), 4),
        "suite_wq_tasks_half_covered_in_train_bin": int(n_half),
        "suite_wq_dev_ruler_overlapping_shingles": int(suite_dev_overlap),
        "suite_wq_dev_ruler_note": "common-English boilerplate overlap with the frozen dev-ruler "
                                   "task sequences (eval-vs-eval; no task is shared); the E12 "
                                   "suite scan also covers the per-fact segment encodings",
        "entity_disjointness": {
            "train_names": TRAIN_NAMES, "test_names": TEST_NAMES,
            "train_objects": TRAIN_OBJECTS, "test_objects": TEST_OBJECTS,
            "name_overlap": sorted(set(TRAIN_NAMES) & set(TEST_NAMES)),
            "object_overlap": sorted(set(TRAIN_OBJECTS) & set(TEST_OBJECTS)),
            "note": "E12 training (plan) uses TRAIN names/objects only; the frozen E11 suites "
                    "use TEST names/objects for the synthetic axes (verified by _suite_checks); "
                    "anchor = frozen E10b suite; axis4 prose may contain a train-split name",
        },
        "segment_checks": {k: {"ok": v["ok"], "detail": v["detail"]} for k, v in seg_chk.items()},
        "segment_stats": seg_stats,
        "suite_stats": sc_stats,
        "ntp_windows_source": "frozen parent plan (runs/gs8k_dev/windows.json), full prefix "
                              "verified 0 hits by the read-only parent/E8 leakage audit "
                              "(runs/plastic_8k_2l/leakage_2l.json, sha-checked)",
        "parent_leakage_sha256": sha_or_none(p8.LEAKAGE_PATH),
        "e10_leakage_sha256": sha_or_none(e10.LEAK_PATH),
        "e11_leakage_sha256": sha_or_none(E11_ART / "leakage_e11.json"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    LEAK_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEAK_PATH.write_text(json.dumps(_jsonable(leak), indent=1), encoding="utf-8")
    bad = bool(hit_train or tail_hits or gap_bad or writer_len_bad or cand_in_filler or
               multi_bad or seg_bad or n_half > 0 or sc_probs or seg_probs)
    print(f"[e12-leak] train {hit_train}/{n_train} tail={tail_hits} gap={gap_bad} "
          f"writer_span={writer_len_bad} cand_in_filler={cand_in_filler} multi={multi_bad} "
          f"seg={seg_bad}; suite {n_suite} heldout_streams={suite_heldout_hits} "
          f"train_bin_match_shingles={len(matched_vals)} tasks_touched={len(task_matches)} "
          f"max_frac={leak['suite_wq_max_task_shingle_match_fraction_in_train_bin']} "
          f"dev_overlap={suite_dev_overlap} suite_problems={sc_probs} seg_problems={seg_probs} "
          f"({leak['elapsed_s']}s)", flush=True)
    if bad:
        raise RuntimeError(f"E12 leakage/gap audit failed: see {LEAK_PATH}")
    return leak


# ===================================================================== audit
def check_parents() -> dict:
    out = {"schema": "e12_parents_v1", "card_e12": CARD, "files": {}, "ok": True,
           "problems": []}
    for relp, sha_exp in PARENT_SHA256.items():
        got = sha_or_none(ROOT / relp)
        ok = (got == sha_exp)
        out["files"][relp] = {"expected": sha_exp, "got": got, "ok": bool(ok)}
        if not ok:
            out["problems"].append(f"parent hash mismatch {relp}: {got} != {sha_exp}")
    out["ok"] = len(out["problems"]) == 0
    return out


def check_frozen() -> dict:
    out = {"schema": "e12_frozen_v1", "card_e12": CARD, "files": {}, "ok": True, "problems": []}
    for relp, sha_exp in FROZEN_SHA256.items():
        got = sha_or_none(ROOT / relp)
        ok = (got == sha_exp)
        out["files"][relp] = {"expected": sha_exp, "got": got, "ok": bool(ok)}
        if not ok:
            out["problems"].append(f"frozen asset hash mismatch {relp}: {got} != {sha_exp}")
    meta = _read_json(p8.DEV_META)
    out["dev_tasks_sha_matches_meta"] = bool(meta.get("tasks_sha256") == FROZEN_V1_TASKS_SHA)
    out["frozen_v1_unchanged"] = bool(sha_or_none(p8.DEV_TASKS) == FROZEN_V1_TASKS_SHA)
    out["ok"] = bool(out["ok"] and out["dev_tasks_sha_matches_meta"] and out["frozen_v1_unchanged"])
    return out


def audit_cmd(args=None):
    t0 = time.time()
    out = {"schema": "plastic_8k_2l_e12_audit_v1", "created_utc": now_utc(), "card_e12": CARD,
           "objective_spec": {
               "loss": "CE_ntp + 0.01 * mean_{5 slots} CE_fact", "lam_fact": LAM_FACT,
               "fact_slots_per_step": N_FACT_SLOTS, "slot_names": list(TRAIN_SLOT_NAMES),
               "slot2_kinds": list(SLOT2_KINDS), "multi_train_k": list(MULTI_TRAIN_K),
               "train_gaps": list(TRAIN_GAPS)},
           "interface_spec": interface_spec(), "efficiency_spec": efficiency_spec(),
           "thresholds": {"anchor_top1_min": ANCHOR_TOP1_MIN, "axis1": THRESH_AXIS1,
                          "axis2": {str(k): v for k, v in THRESH_AXIS2.items()},
                          "axis3_gap": {str(k): v for k, v in THRESH_AXIS3_GAP.items()},
                          "axis3_distract": dict(THRESH_AXIS3_DISTRACT), "axis4": THRESH_AXIS4,
                          "collision_max_axis2_k8": COLLISION_MAX_AXIS2_K8,
                          "collision_max_distract": COLLISION_MAX_DISTRACT,
                          "lang_ni_margin_bpb": LANG_NI_MARGIN_BPB, "fact_floor": FACT_FLOOR},
           "checks": {}}
    problems = []

    def chk(name, cond, detail=None):
        ok = bool(cond)
        out["checks"][name] = {"ok": ok, "detail": detail}
        if not ok:
            problems.append(name)
        return ok

    # constants
    chk("constants", K_TOKENS == 8 and K_TOKENS_WIDE == 16 and BANK_RANK == 64 and
        BANK_MAX_POS == 64 and BANK_ADDED_PARAMS == 227840 and MEM_POS_PARAMS == 3072 and
        ADDED_PARAMS == 230912 and TOTAL_PARAMS == 7017728 and PLAIN_PARAMS == 6786816 and
        WIDE_TOTAL_PARAMS == 7223552 and WIDE_ADDED_PARAMS == 436736 and LAM_FACT == 0.01 and
        N_FACT_SLOTS == 5 and MULTI_TRAIN_K == (2, 4, 8) and SLOT2_KINDS ==
        ("multi_k2", "multi_k4", "multi_k8", "distract_entity", "distract_object") and
        TRAIN_GAPS == (64, 192, 448) and BUDGETS[FAST]["steps"] == 300 and
        BUDGETS[FULL]["steps"] == 34179 and BUDGETS[FULL]["tokens_total"] == 139997184 and
        SEED == 20261227 and DATA_SEED == 20261224 and PLAN_SEED == 20261228 and
        SUITE_SEED == 20261229 and len(ARMS) == 4 and len(ARMS) <= 4,
        {"arms": list(ARMS), "total_k8": TOTAL_PARAMS, "total_wide": WIDE_TOTAL_PARAMS,
         "plain": PLAIN_PARAMS})
    chk("thresholds_and_families",
        THRESH_AXIS1 == 0.60 and THRESH_AXIS2 == {1: 0.90, 2: 0.80, 4: 0.60, 8: 0.40} and
        THRESH_AXIS3_GAP == {0: 0.90, 64: 0.80, 192: 0.80, 448: 0.80, 704: 0.60} and
        THRESH_AXIS3_DISTRACT == {"distract_entity": 0.70, "distract_object": 0.70} and
        THRESH_AXIS4 == 0.60 and ANCHOR_TOP1_MIN == 0.90 and FACT_FLOOR == 0.30 and
        HOLM_M_SUITE == 4 and HOLM_M_ANCHOR == 5 and HOLM_M_LM == 6 and HOLM_M_HARM == 4 and
        LANG_NI_MARGIN_BPB == 0.02 and COLLISION_MAX_AXIS2_K8 == 0.20 and
        COLLISION_MAX_DISTRACT == 0.15 and len(ANCHOR_COMPARISONS) == 5 and
        len(LM_COMPARISONS) == 6 and len(RECALL_COMPARISONS) == 3 and
        len(SUITE_SHA256) == 5 and set(READ_ALL) == {
            READ_GENERALIZES, READ_LANG_HARM, READ_ANCHOR_FAILED, READ_SINGLEFACT_REGRESSION,
            READ_K16_ONLY, READ_BINDING_FAILED, READ_SLOT_MEM_FAILED, READ_UNCLEARED},
        None)

    # parents + frozen
    par = check_parents()
    out["parents"] = par
    chk("parents_ok", par["ok"], par["problems"][:5])
    fr = check_frozen()
    out["frozen"] = fr
    chk("frozen_ok", fr["ok"], fr["problems"][:5])

    # E10 anchor taskbed integrity (read-only frozen suites)
    try:
        meta10 = _read_json(E10_PLAN_META)
        sv = sha_or_none(ANCHOR_VAL)
        st = sha_or_none(ANCHOR_TEST)
        anchor_tasks = load_anchor_tasks()
        chk("e10_anchor_suites_intact",
            sv == meta10["suite_val_sha256"] and st == meta10["suite_test_sha256"] and
            len(anchor_tasks) == 600 and all(len(t["b_ids"]) == EARLY_GAP for t in anchor_tasks),
            {"n": len(anchor_tasks), "val_sha": sv, "test_sha": st})
    except Exception as ex:  # pragma: no cover
        chk("e10_anchor_suites_intact", False, {"error": str(ex)})

    # frozen E11 suites (read-only evaluation taskbed)
    try:
        pm11 = _read_json(E11_PLAN_META)
        ok11 = True
        det = {}
        for s in SUITES_E11:
            got = sha_or_none(SUITE_FILE[s])
            det[s] = {"got": got, "pinned_e12": SUITE_SHA256[s],
                      "e11_meta": (pm11.get("suite_sha256") or {}).get(s)}
            ok11 = ok11 and got == SUITE_SHA256[s] and got == (pm11.get("suite_sha256") or {}).get(s)
        chk("e11_frozen_suites_pinned", ok11, det)
        e11_plan_ok = (sha_or_none(E11_PLAN_NPZ) == PARENT_SHA256.get("runs/plastic_8k_2l_e11/e11_plan_train.npz")
                       and sha_or_none(E11_PLAN_META) == PARENT_SHA256.get("runs/plastic_8k_2l_e11/plan_meta.json"))
        chk("e11_readonly_plan_and_meta_pinned", e11_plan_ok,
            {"plan_sha": sha_or_none(E11_PLAN_NPZ), "meta_sha": sha_or_none(E11_PLAN_META)})
    except Exception as ex:
        chk("e11_frozen_suites_pinned", False, {"error": str(ex)})
        chk("e11_readonly_plan_and_meta_pinned", False, {"error": str(ex)})

    # E12 plan + frozen E11 suites structural + segment checks
    try:
        pm = _read_json(PLAN_META)
        plan = load_e12_plan()
        plan_ok = bool(sha_or_none(PLAN_NPZ) == pm.get("train_plan_sha256") and
                       int(plan["steps"]) == PLAN_STEPS and
                       pm.get("seed_model") == SEED and pm.get("seed_plan") == PLAN_SEED and
                       pm.get("slot2_kinds") == list(SLOT2_KINDS))
        chk("e12_plan_pinned", plan_ok,
            {"plan_sha": sha_or_none(PLAN_NPZ), "meta_plan_sha": pm.get("train_plan_sha256"),
             "steps": int(plan["steps"]), "slot2_kinds": pm.get("slot2_kinds")})
        suites = {s: load_e12_suite(s) for s in SUITES_E11}
        sc_chk, sc_probs, stats = _suite_checks(suites)
        out["suite_checks"] = sc_chk
        chk("frozen_e11_suite_checks", not sc_probs, sc_probs)
        seg_chk, seg_probs, seg_stats = _segment_checks(suites)
        out["segment_checks"] = seg_chk
        chk("frozen_e11_segment_checks", not seg_probs, seg_probs)
    except Exception as ex:
        chk("e12_plan_pinned", False, {"error": str(ex)})
        chk("frozen_e11_suite_checks", False, {"error": str(ex)})
        chk("frozen_e11_segment_checks", False, {"error": str(ex)})

    # leakage json
    if LEAK_PATH.exists():
        lk = _read_json(LEAK_PATH)
        chk("leakage_clean",
            lk.get("train_plan_streams_with_heldout_shingle") == 0 and
            lk.get("train_plan_tail_candidate_hits") == 0 and
            lk.get("train_plan_gap_violations") == 0 and
            lk.get("train_plan_writer_span_violations") == 0 and
            lk.get("train_plan_candidate_in_filler") == 0 and
            lk.get("train_plan_multi_structure_violations") == 0 and
            lk.get("train_plan_segment_violations") == 0 and
            lk.get("suite_wq_tasks_half_covered_in_train_bin") == 0,
            {"train_streams": lk.get("train_plan_streams_checked"),
             "hits": lk.get("train_plan_streams_with_heldout_shingle"),
             "tail": lk.get("train_plan_tail_candidate_hits"),
             "multi": lk.get("train_plan_multi_structure_violations"),
             "seg": lk.get("train_plan_segment_violations"),
             "half_covered_suite_tasks": lk.get("suite_wq_tasks_half_covered_in_train_bin")})
    else:
        chk("leakage_clean", False, {"error": "missing leakage_e12.json"})

    # sanity json
    if SANITY_PATH.exists():
        sn = _read_json(SANITY_PATH)
        chk("sanity_all_ok", bool(sn.get("all_ok")), {"problems": sn.get("problems")})
    else:
        chk("sanity_all_ok", False, {"error": "missing sanity.json"})

    # interface checks (re-run in the audit process)
    ic, ip = _interface_checks(tiny=True)
    out["interface_checks"] = ic
    chk("interface_checks", not ip, ip)

    # own files sha (informational snapshot at audit time)
    own = {}
    for relp in (MODULE, PROTOCOL, "configs/plastic_8k_2l_e12.json",
                 "tests/test_plastic_8k_2l_e12.py", "local_plastic_8k_2l_e12_run.sh",
                 "rental_e12_run.sh", "build_e12_rental_bundle.sh"):
        own[relp] = sha_or_none(ROOT / relp)
    out["own_files_sha256"] = own
    out["problems"] = problems
    out["all_ok"] = len(problems) == 0
    out["elapsed_s"] = round(time.time() - t0, 1)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[e12-audit] all_ok={out['all_ok']} problems={problems} ({out['elapsed_s']}s) "
          f"wrote {AUDIT_PATH}", flush=True)
    if problems:
        sys.exit(1)
    return out


# ===================================================================== snapshot / smoke / layout / config
def snapshot_full_cmd(args=None):
    FULL_SNAP_DIR.mkdir(parents=True, exist_ok=True)
    man_path = FULL_SNAP_DIR / "snapshot_manifest.json"
    if man_path.exists() and not getattr(args, "force", False):
        print(f"[e12-snapshot] exists, skipping {man_path}", flush=True)
        return _read_json(man_path)
    for src, dst in ((ROOT / MODULE, FULL_SNAP_DIR / f"code_snapshot_{MODULE}"),
                     (ROOT / PROTOCOL, FULL_SNAP_DIR / f"code_snapshot_{PROTOCOL}"),
                     (CONFIG_MIRROR, FULL_SNAP_DIR / "code_snapshot_configs_plastic_8k_2l_e12.json")):
        if src.exists():
            dst.write_bytes(src.read_bytes())
    man = {
        "schema": "plastic_8k_2l_e12_full_snapshot_v1", "created_utc": now_utc(), "card_e12": CARD,
        "label": EVIDENCE_LABEL[FULL], "budget": budget_spec(FULL),
        "objective_spec": {"loss": "CE_ntp + 0.01 * mean_{5 slots} CE_fact", "lam_fact": LAM_FACT,
                           "fact_slots_per_step": N_FACT_SLOTS, "slot_names": list(TRAIN_SLOT_NAMES)},
        "interface_spec": interface_spec(), "efficiency_spec": efficiency_spec(),
        "arms": {a: ARM_SPECS[a] for a in ARMS},
        "module_sha256": sha_or_none(ROOT / MODULE),
        "protocol_sha256": sha_or_none(ROOT / PROTOCOL),
        "config_sha256": sha_or_none(CONFIG_MIRROR),
        "plan_npz_sha256": sha_or_none(PLAN_NPZ),
        "suite_sha256": {s: sha_or_none(SUITE_FILE[s]) for s in SUITES_E11},
        "e10_full_results_sha256": sha_or_none(E10_FULL_RESULTS),
        "e10c_full_results_sha256": sha_or_none(E10C_FULL_RESULTS),
        "e11_full_results_sha256": sha_or_none(E11_FULL_RESULTS),
        "e11_plan_npz_sha256": sha_or_none(E11_PLAN_NPZ),
        "seed": SEED, "data_seed": DATA_SEED, "plan_seed": PLAN_SEED, "suite_seed": SUITE_SEED,
        "parents_ok": check_parents()["ok"], "frozen_ok": check_frozen()["ok"],
        "note": ("isolated full-budget snapshot written BEFORE any full-budget training; full "
                 "training refuses to start unless this manifest exists and the module sha and "
                 "budget constants match; full runs only on the operator's GPU (local chunked "
                 "on the Windows RTX 3050 by default; a Linux rental is optional but the "
                 "init-digest pins are Windows-torch specific)."),
    }
    man_path.write_text(json.dumps(_jsonable(man), indent=1), encoding="utf-8")
    print(f"[e12-snapshot] wrote {man_path}", flush=True)
    return man


def check_full_snapshot():
    man_path = FULL_SNAP_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError(f"missing full snapshot manifest {man_path}; run "
                           f"`plastic_8k_2l_e12.py snapshot-full` before full training")
    man = _read_json(man_path)
    cur = sha_or_none(ROOT / MODULE)
    if man.get("module_sha256") != cur:
        raise RuntimeError(f"module sha changed since snapshot ({man.get('module_sha256')} != {cur})")
    if int(man["budget"]["steps"]) != BUDGETS[FULL]["steps"] or \
            int(man["budget"]["tokens_total"]) != BUDGETS[FULL]["tokens_total"]:
        raise RuntimeError("full budget constants differ from snapshot manifest")
    for key, path in (("plan_npz_sha256", PLAN_NPZ),
                      ("e10_full_results_sha256", E10_FULL_RESULTS),
                      ("e10c_full_results_sha256", E10C_FULL_RESULTS),
                      ("e11_full_results_sha256", E11_FULL_RESULTS),
                      ("e11_plan_npz_sha256", E11_PLAN_NPZ)):
        if man.get(key) and sha_or_none(path) != man.get(key):
            raise RuntimeError(f"{key} changed since snapshot")
    for s, sha in (man.get("suite_sha256") or {}).items():
        if sha_or_none(SUITE_FILE[s]) != sha:
            raise RuntimeError(f"suite {s} changed since snapshot")
    if int(man.get("seed", -1)) != SEED:
        raise RuntimeError("seed constants differ from snapshot manifest")
    return man


def smoke_cmd(args=None):
    dev = p8.device_of(getattr(args, "device", None))
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    win_data = p8.load_windows()
    plan = load_e12_plan()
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
        if bank is not None:
            bank.train()
        ps = list(model.parameters()) + (list(bank.parameters()) if bank is not None else [])
        opt = torch.optim.AdamW(ps, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1)
        times, losses = [], []
        for s in range(4):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            ts = e12_tasks_for_step(plan, s, mm=mm)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                enabled=dev.type == "cuda"):
                loss, info = e12_step_loss(model, bank, mm, win_data["steps_data"][s], book_start,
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
        rec = {"schema": "plastic_8k_2l_e12_smoke_v1", "created_utc": now_utc(), "card_e12": CARD,
               "arm": arm, "device": str(dev), "step_times_s": times,
               "steady_step_s": round(steady, 4),
               "tokens_per_s": round(TOKENS_PER_STEP / max(steady, 1e-9), 1),
               "losses": losses, "peak_vram_mb": None if peak is None else round(peak, 1),
               "full_train_est_hours": round(steady * BUDGETS[FULL]["steps"] / 3600.0, 2),
               "n_params": int(sum(p.numel() for p in ps))}
        (SMOKE_DIR / f"smoke_{arm}.json").write_text(json.dumps(_jsonable(rec), indent=1),
                                                     encoding="utf-8")
        rows[arm] = rec
        print(f"[e12-smoke] {arm} steady={rec['steady_step_s']}s/tok_s={rec['tokens_per_s']} "
              f"peak_vram_mb={rec['peak_vram_mb']} est_full_h={rec['full_train_est_hours']} "
              f"losses={losses}", flush=True)
        del model, bank, opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def layout_table():
    print(f"E12 multi-fact binding/capacity repair (seed {SEED}) — 2L/8k selective "
          f"attention-read memory-token interface (card {CARD}) — analytic accounting")
    print(f"{'arm':<26}{'kind':<8}{'mode':<10}{'params':>10}{'added':>9}{'flops/tok':>12}")
    for arm in ARMS:
        b = analytic_param_breakdown(arm)
        f = flops_per_token(arm)
        print(f"{arm:<26}{ARM_SPECS[arm]['kind']:<8}{ARM_SPECS[arm]['mode']:<10}"
              f"{b['total']:>10,}{b['added_vs_plain']:>9,}{f['total']:>12,}")
    print("efficiency:", json.dumps(efficiency_spec(), indent=1))


def dump_config_cmd(args=None):
    plan_meta = _read_json(PLAN_META) if PLAN_META.exists() else {}
    cfg = {
        "schema": "plastic_8k_2l_e12_config_v1", "card_e12": CARD,
        "parent_e11_card": PARENT_E11_CARD,
        "parent_e10c_card": PARENT_E10C_CARD, "parent_e10b_card": PARENT_E10B_CARD,
        "parent_e10_card": PARENT_E10_CARD, "parent_2l_card": PARENT_2L_CARD,
        "protocol": PROTOCOL, "module": MODULE, "status": "PRE_REGISTERED_BEFORE_ANY_RUN",
        "question": ("E12: remove the E11 multi-fact / distractor collision failure at 2L/8k "
                     "(pooled writer superposes facts) with a fact-slot-resolved writer, while "
                     "keeping E11 single-fact generalization and frozen-8k language health; "
                     "slot-resolved writer vs widened K=16 pooled writer vs E11 pooled memory; "
                     "frozen E11 suites read-only; fast gate + validated rental bundle; no 6L/8k "
                     "port."),
        "seed": SEED, "data_seed": DATA_SEED, "plan_seed": PLAN_SEED, "suite_seed": SUITE_SEED,
        "objective_spec": {"loss": "CE_ntp + 0.01 * mean_{5 slots} CE_fact", "lam_fact": LAM_FACT,
                           "fact_slots_per_step": N_FACT_SLOTS, "slot_names": list(TRAIN_SLOT_NAMES),
                           "slot2_kinds": list(SLOT2_KINDS),
                           "slot_definitions": {
                               "syn_poss": "single synthetic possessive (E10b template), TRAIN names/objects",
                               "nat": "E10b natural early-fact sentence from the frozen train stream",
                               "multi": "kind = s % 5: multi_k2 / multi_k4 / multi_k8 (k simultaneous "
                                        "possessive facts, distinct (name,obj) pairs and places) / "
                                        "distract_entity (2 same-name facts) / distract_object "
                                        "(2 same-object facts)",
                               "varied": "single synthetic with one of 4 training-only varied (fact,query) templates",
                               "gap": "single synthetic possessive, writer input = A + g filler, g in {64,192,448}"}},
        "interface_spec": interface_spec(), "efficiency_spec": efficiency_spec(),
        "arms": {a: {"spec": ARM_SPECS[a], "param_breakdown": analytic_param_breakdown(a),
                     "flops_per_token": flops_per_token(a), "ruler_standard_mode": RULER_MODE_STD[a],
                     "ruler_plugs": list(RULER_PLUGS[a]), "fact_modes": list(FACT_MODES[a])}
                 for a in ARMS},
        "budgets": {b: budget_spec(b) for b in (FAST, FULL)},
        "templates": {"T_FACT_POSS": T_FACT_POSS, "T_QUERY_POSS": T_QUERY_POSS,
                      "TRAIN_VARIED": [list(x) for x in TRAIN_VARIED],
                      "HELDOUT_QUERY": list(HELDOUT_QUERY), "NAT_QUERY": NAT_QUERY},
        "taskbed": {"plan_npz": _rel(PLAN_NPZ),
                    "suite_files": {s: _rel(SUITE_FILE[s]) for s in SUITES_E11},
                    "suites_note": "frozen E11 suites READ-ONLY (never rebuilt); plan_npz = E12 plan",
                    "suites_n": dict(SUITE_N), "axis1_per_template": AXIS1_PER_TEMPLATE,
                    "axis2_ks": list(AXIS2_KS), "axis2_per_k": AXIS2_PER_K,
                    "axis3_gaps": list(AXIS3_GAPS), "axis3_per_gap": AXIS3_PER_GAP,
                    "axis3_distract_kinds": list(AXIS3_DISTRACT_KINDS),
                    "axis3_distract_per_kind": AXIS3_DISTRACT_PER_KIND,
                    "axis4_n": AXIS4_N, "writer_span": WRITER_SPAN, "cluster_span": CLUSTER_SPAN,
                    "plan_sha256": plan_meta.get("train_plan_sha256"),
                    "suite_sha256": dict(SUITE_SHA256),
                    "max_seg_tokens": MAX_SEG_TOKENS},
        "endpoints": {
            "anchor": {"suite": "frozen E10b/E10 test suite 600", "holm_m": HOLM_M_ANCHOR,
                       "floor": FACT_FLOOR, "top1_min": ANCHOR_TOP1_MIN,
                       "comparisons": [[a, ma, b, mb, lab, kind] for a, ma, b, mb, lab, kind in ANCHOR_COMPARISONS]},
            "axes": {"axis1_threshold": THRESH_AXIS1,
                     "axis2_thresholds": {str(k): v for k, v in THRESH_AXIS2.items()},
                     "axis3_gap_thresholds": {str(k): v for k, v in THRESH_AXIS3_GAP.items()},
                     "axis3_distract_thresholds": dict(THRESH_AXIS3_DISTRACT),
                     "axis4_threshold": THRESH_AXIS4,
                     "collision_max_axis2_k8": COLLISION_MAX_AXIS2_K8,
                     "collision_max_distract": COLLISION_MAX_DISTRACT,
                     "controls": ["vs_shuffled_arm", "vs_plain_truncated", "vs_own_memoff",
                                  "vs_plain_note"],
                     "wide_controls": ["vs_shuffled_next", "vs_plain_truncated", "vs_own_memoff",
                                       "vs_plain_note"],
                     "holm_m_per_suite": HOLM_M_SUITE,
                     "ci": "paired exact two-sided McNemar + task & book-cluster bootstrap 95% CI "
                           "(n_boot=4000, seed=1234); gain cleared iff diff>0, both CIs exclude 0, "
                           "Holm p<.05, acc >= 30% floor"},
            "language_health": {"lm_block": {"holm_m": HOLM_M_LM, "ni_margin_bpb": LANG_NI_MARGIN_BPB,
                                             "comparisons": [[a, b, lab] for a, b, lab in LM_COMPARISONS]},
                                "no_harm_families": list(NO_HARM_FAMILIES),
                                "no_harm_comparator": E10_PLAIN_REF, "no_harm_holm_m": HOLM_M_HARM,
                                "retention_guard": "per arm", "memoff_parity": "primary",
                                "forced_memory_stress": {"arm": PRIMARY, "plug": "forced_mem",
                                                         "holm_m": HOLM_M_STRESS, "descriptive": True}},
            "recall_far_secondary": {"holm_m": HOLM_M_RECALL, "floor": 0.05,
                                     "comparisons": [[a, b, lab] for a, b, lab in RECALL_COMPARISONS]},
        },
        "readings": {"success": READ_GENERALIZES, "failure_labels": list(READ_ALL[1:]),
                     "precedence": ["language_harm", "anchor", "single_fact_regression",
                                    "binding_failed", "k16_only", "slot_mem_failed",
                                    "controls_uncleared"],
                     "fast_gate_success": FAST_GATE_OK, "fast_gate_fail": FAST_GATE_FAIL,
                     "audit_suffix": "_AUDIT_NOT_OK"},
        "fast_gate": ["i_all_completed_finite_loss_decreased", "ii_mechanism_engaged",
                      "iii_objective_language_sanity", "iv_audit_ok"],
        "parent_sha256": PARENT_SHA256, "frozen_sha256": FROZEN_SHA256,
        "init_digests": {"e10c_20261225": E10C_INIT_DIGEST_20261225,
                         "e11_20261226": E11_INIT_DIGEST_20261226,
                         "m2_plain_20261226": M2_PLAIN_INIT_DIGEST_20261226,
                         "e12_20261227": E12_INIT_DIGEST_20261227,
                         "e12_wide_20261227": E12_WIDE_INIT_DIGEST_20261227,
                         "m2_plain_20261227": M2_PLAIN_INIT_DIGEST_20261227},
        "readonly_e10_refs": {"e10_full_results": _rel(E10_FULL_RESULTS),
                              "e10_full_results_sha256": sha_or_none(E10_FULL_RESULTS),
                              "e10c_full_results": _rel(E10C_FULL_RESULTS),
                              "e10c_full_results_sha256": sha_or_none(E10C_FULL_RESULTS)},
        "readonly_e11_refs": {"e11_full_results": _rel(E11_FULL_RESULTS),
                              "e11_full_results_sha256": sha_or_none(E11_FULL_RESULTS),
                              "e11_reading": E11_READING},
        "ready": bool(plan_meta.get("train_plan_sha256")),
        "no_6l_port": True, "worker_must_not_rent": True, "worker_must_not_push": True,
    }
    CONFIG_MIRROR.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_MIRROR.write_text(json.dumps(_jsonable(cfg), indent=1), encoding="utf-8")
    print(f"[e12-config] wrote {CONFIG_MIRROR}", flush=True)
    return cfg


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("layout", help="analytic param/FLOP table")
    sub.add_parser("sanity", help="tiny CPU sanity checks")
    p = sub.add_parser("build-plan", help="build the frozen E12 train plan (suites = frozen E11)")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--out-dir", dest="out_dir", default=None)
    sub.add_parser("leakage", help="16-token shingle + structural leakage audit")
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
    p = sub.add_parser("eval-fact", help="E11 + anchor suite eval")
    p.add_argument("--arm", required=True, choices=list(ARMS))
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=[FAST, FULL])
    p.add_argument("--mode", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("summarize", help="paired stats + reading -> results json/md")
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=[FAST, FULL])
    sub.add_parser("dump-config", help="write configs/plastic_8k_2l_e11.json")
    args = ap.parse_args()
    if args.cmd == "layout":
        layout_table()
    elif args.cmd == "sanity":
        sanity_cmd(args)
    elif args.cmd == "build-plan":
        build_plan_cmd(args)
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
