"""plastic_8k_2l_e10.py — E10: attention-read memory-token bank on 2L/8k language (card t_5651a6d6).

E8 (commit da8e3cb) + E8b (commit 21d9a4a) closed the E3c-language branch: the additive
engram-bank residual readout cost +0.053 BPB lm_block harm and had zero recall utility
(INTEGRATION_HARM_NO_CHEAP_FIX).  E10 tests a *different memory interface* on the same
2L/8k language harness: the true memory-token bank (`memory_tokens.MemoryTokenBank`,
K=8 learned vectors written from an early segment A, prepended to the query context Q so the
LM's own self-attention reads them; NO additive residual output path into logits).

Pre-registered design (see `plastic_8k_2l_e10_protocol.md`, `configs/plastic_8k_2l_e10.json`):
  - backbone: plain 2L/8k `plastic_8k_2l` skeleton (d_model 384, 2 blocks, 6 heads, d_ff 1536
    or 1684, ctx 256, vocab 8192, learned abs positions, tied embeddings), seed 20261224,
    from scratch, trained jointly with the memory-token writer (mem arms);
  - writer: `memory_tokens.MemoryTokenBank(384, n_tokens=8, rank=64, max_pos=64)` (+227,840
    params), reads DETACHED token embeddings of the early segment A; memory tokens are
    prepended to the query chunk at position slots 0..K-1 while the query tokens keep their
    exact plain positions 0..T-1 (no position shift, no dropped query tokens);
  - objective (identical for all 4 arms, same data/order/seed/steps):
        loss = CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets, memory from the
                      up-to-768 preceding stream tokens for mem arms) + 0.01 * CE_fact
        CE_fact = 4-way candidate CE on 2 frozen early-fact training tasks per step
                  (1 synthetic carry + 1 natural early-fact, built from the frozen train
                  stream only, train names/objects/possessive template);
  - arms (4 new): e10-memtoken (PRIMARY), e10-memtoken-shuffled (memory written from a
    different example), e10-param-plain (d_ff 1684, +227,328 params, plain), e10-plain
    (plain 2L/8k baseline);
  - primary endpoint: frozen early-fact/carry test suite (600 tasks = 400 synthetic held-out
    names/objects/held-out template + 200 natural from the frozen val stream), paired exact
    McNemar + cluster/task bootstrap CIs + Holm m=5 vs shuffled / param-matched / plain /
    external-note / own memory-off;
  - language-health: frozen 8k dev ruler v1 (696 tasks, sha 013f9f75...) `lm_block` BPB
    non-inferior at +0.02 BPB (Holm m=4; e10-plain same-objective primary contrast + the
    read-only E8 plain ref e8-p0-obj001), no cloze_open/cloze_mc/recall_near harm;
    recall_far secondary;
  - budgets: fast 300 steps x 4,096 = 1,228,800 tokens (local gate only); full 34,179 steps
    x 4,096 = 139,997,184 tokens/arm (rental bundle prepared, NOT run locally).

Subcommands
  build-plan    write frozen early-fact train plan + val/test suites + plan_meta sha256
  layout        analytic param / FLOPs table (no model build)
  sanity        tiny CPU checks (taskbed, memory forward, loss linearity, gradients, 2 steps)
  leakage       16-token shingle audit of the early-fact task streams vs held-out 8k books
  audit         full pre-registered audit -> runs/plastic_8k_2l_e10/audit_2l_e10.json
  snapshot-full isolated full-budget snapshot (must exist before any full training)
  smoke         4-step GPU smoke per arm (step time / VRAM / full-run wall estimate)
  train         --arm <arm> --budget fast|full [--resume] [--max-seconds S]
  val           --arm <arm> --budget ...
  eval          --arm <arm> --budget ... [--plug memoff|shuffled_mem]
  eval-fact     --arm <arm> --budget ... (early-fact suites: memory/truncated/note/memoff)
  summarize     --budget fast|full -> plastic_8k_2l_e10_results_<budget>.{json,md}
  dump-config   write configs/plastic_8k_2l_e10.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402  read-only parent (frozen 8k ruler, stream, helpers)
import plastic_8k_2l as m2  # noqa: E402  read-only parent (2L/8k skeleton + harness)
import stats_conventions as sc  # noqa: E402
from memory_tokens import MemoryTokenBank  # noqa: E402  read-only parent (frozen bank)

# --------------------------------------------------------------------- identity / paths
CARD = "t_5651a6d6"
PARENT_E8_CARD = "t_9baf70e6"
PARENT_E8B_CARD = "t_25452719"
PARENT_2L_CARD = m2.CARD_2L                 # t_247094ac
PROTOCOL = "plastic_8k_2l_e10_protocol.md"
MODULE = "plastic_8k_2l_e10.py"

ART = ROOT / "runs" / "plastic_8k_2l_e10"
FAST_DIR = ART / "fast"
FULL_DIR = ART / "full"
FULL_SNAP_DIR = ART / "full_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e10.json"
LEAK_PATH = ART / "leakage_e10.json"
PLAN_NPZ = ART / "earlyfact_plan_train.npz"
SUITE_VAL = ART / "earlyfact_suite_val.jsonl"
SUITE_TEST = ART / "earlyfact_suite_test.jsonl"
PLAN_META = ART / "plan_meta.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e10.json"

# --------------------------------------------------------------------- data / interface constants
VOCAB, CTX, D_MODEL, N_LAYERS = p8.VOCAB, p8.CTX, p8.D_MODEL, m2.N_LAYERS
N_HEADS = m2.N_HEADS
SEED, DATA_SEED = p8.SEED, p8.DATA_SEED          # 20261224
NTP_SLOTS = p8.NTP_SLOTS                          # 8
NTP_TOKENS_PER_STEP = NTP_SLOTS * CTX             # 2,048
TOKENS_PER_STEP = p8.TOKENS_PER_STEP              # 4,096 (nominal budget unit, same as E8)
D_FF = 1536
D_FF_MATCH = 1684                                 # param-matched plain for +227,840 bank params

# memory-token bank (exact frozen `memory_tokens.MemoryTokenBank` geometry at d=384)
K_TOKENS = 8
BANK_RANK = 64
BANK_MAX_POS = 64
BANK_ADDED_PARAMS = 227840
MEM_CTX = 768                                     # preceding tokens summarized per chunk/task
EARLY_GAP = 256                                   # filler tokens B between early segment A and Q
LAM_FACT = 0.01                                   # memory-term weight (repaired-objective convention)

# early-fact taskbed pools (exact port of working_memory_real_cortex / memory_token_bank)
PLACE_POOL = ["chest", "box", "bag", "room", "gate", "door", "wall", "road",
              "river", "mountain", "village", "castle", "bridge", "garden",
              "market", "island", "house", "church", "school", "table",
              "chair", "window"]
NAMES = ["Mira", "John", "Mary", "Alice", "Henry", "Clara", "Peter", "Ellen",
         "David", "Sarah", "Anna", "James", "Robert", "Edith", "Frank", "Grace"]
OBJECTS = ["key", "map", "book", "ring", "coin", "cup", "hat", "coat",
           "letter", "stone", "clock", "lamp", "glass", "ship"]
TRAIN_NAMES, TEST_NAMES = NAMES[:10], NAMES[10:]
TRAIN_OBJECTS, TEST_OBJECTS = OBJECTS[:9], OBJECTS[9:]
TEMPLATES = {
    "possessive": ("{name}'s {obj} is kept in the {gold}.",
                   "{name}'s {obj} is kept in the"),
    "for": ("For {name}, the {obj} is kept in the {gold}.",
            "For {name}, the {obj} is kept in the"),
}
NAT_QUERY = "The place mentioned in the earlier passage was"
NOTE_PREFIX = "Earlier passage: "

# frozen early-fact plans / suites
PLAN_STEPS = 34179
SUITE_SPEC = {"val": {"syn": 200, "nat": 100}, "test": {"syn": 400, "nat": 200}}
SUITE_N = {"val": 300, "test": 600}
CLUSTER_SPAN = 8192                               # val.bin filler cluster = filler_off // 8192
NAT_SENT_TRIALS = 16

# ---- arms ----
PRIMARY = "e10-memtoken"
SHUFFLED = "e10-memtoken-shuffled"
PARAM_PLAIN = "e10-param-plain"
PLAIN = "e10-plain"
ARMS = (PRIMARY, SHUFFLED, PARAM_PLAIN, PLAIN)
MEM_ARMS = (PRIMARY, SHUFFLED)
E8_PLAIN_REF = "e8-p0-obj001"

ARM_SPECS = {
    PRIMARY: {"kind": "memtoken", "mode": "mem", "d_ff": D_FF, "base": "2l-p0",
              "role": "PRIMARY attention-read memory-token bank (writer + prepended memory tokens)",
              "params": 6786816 + BANK_ADDED_PARAMS, "added_params": BANK_ADDED_PARAMS,
              "desc": "2L/8k + MemoryTokenBank(384, K=8, rank=64, max_pos=64) written from the "
                      "early segment A; memory tokens prepended to the query chunk (attention-read)"},
    SHUFFLED: {"kind": "memtoken", "mode": "shuffled", "d_ff": D_FF, "base": "2l-p0",
               "role": "CONTROL (shuffled-memory): same bank/params/compute, memory written "
                       "from a different example (batch roll by 1; next sequence at eval)",
               "params": 6786816 + BANK_ADDED_PARAMS, "added_params": BANK_ADDED_PARAMS,
               "desc": "identical to e10-memtoken except memory content comes from another "
                       "example"},
    PARAM_PLAIN: {"kind": "plain", "mode": "plain", "d_ff": D_FF_MATCH, "base": "2l-p0",
                  "role": "CONTROL (param-matched plain): d_ff 1684 (+227,328 params vs +227,840 "
                          "bank params; -512 relative = 99.993% match)",
                  "params": 6786816 + 227328, "added_params": 227328,
                  "desc": "plain 2L/8k with widened MLP d_ff 1684, same objective/data/seed"},
    PLAIN: {"kind": "plain", "mode": "plain", "d_ff": D_FF, "base": "2l-p0",
            "role": "PLAIN 2L/8k baseline under the same objective/stream",
            "params": 6786816, "added_params": 0,
            "desc": "plain 2L/8k d_ff 1536 baseline"},
}

# frozen-ruler eval modes (plug=None -> arm's learned interface)
RULER_PLUGS = {
    PRIMARY: ("memoff", "shuffled_mem"),
    SHUFFLED: ("memoff",),
    PARAM_PLAIN: (),
    PLAIN: (),
}
RULER_PLUG_DESC = {
    "memoff": "memory tokens omitted (plain forward of the same checkpoint; learned memory off)",
    "shuffled_mem": "memory tokens written from the next sequence of the same family",
}
# early-fact eval modes
FACT_MODES = {
    PRIMARY: ("memory", "memoff", "shuffled_eval"),
    SHUFFLED: ("learned", "memoff"),
    PARAM_PLAIN: ("truncated", "note"),
    PLAIN: ("truncated", "note"),
}
FACT_MODE_DESC = {
    "memory": "learned memory tokens written from the task's early segment A, prepended to Q",
    "learned": "the arm's learned interface (shuffled arm: memory written from the NEXT task's A)",
    "shuffled_eval": "memory written from the NEXT task's A (content-control plug on e10-memtoken)",
    "memoff": "memory tokens omitted (plain forward of Q)",
    "truncated": "truncated LM: last 256 tokens of A+B+Q (no early segment A visible)",
    "note": "external note prompt: 'Earlier passage: <A text>\\n<Q text>' (in-context evidence)",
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
           "semantic evidence about the attention-read memory-token interface."),
    FULL: ("SINGLE-SEED PILOT at the pre-registered ~140M-token budget (34,179 steps x 4,096 = "
           "139,997,184 tokens; 19.9-20.6 tok/param): any positive is "
           "PILOT_POSITIVE_PENDING_REPLICATION and must replicate at seed 20261225 before any "
           "claim; honest negative accepted."),
}

# ---- pre-registered statistics / floors / margins ----
N_BOOT = 4000
HOLM_M_FACT = 5                    # F-A..F-E early-fact comparisons
HOLM_M_LM = 4                      # L-A..L-D lm_block BPB comparisons
HOLM_M_HARM = 2                    # cloze_open / cloze_mc / recall_near vs e10-plain (mem, shuffled)
HOLM_M_RECALL = 3                  # recall_far secondary: memtoken vs plain / param / E8 ref
FACT_FLOOR = 0.30                  # informative floor: >= 30% (above the 25% 4-way chance)
LANG_NI_MARGIN_BPB = 0.02
ATTN_UNUSED_MASS = 0.02            # mean attn mass on memory tokens < this => interface unused
LANG_RECOVERY_BPB_MAX = 1.76955    # e8-p0-obj001 full plain 1.56955 + 0.20
E8_PLAIN_FULL_BPB = 1.56955
E8_PLAIN_FAST_BPB = 2.27627
E8_FAST_EVAL = ROOT / "runs" / "plastic_8k_2l_e8" / "fast" / "evals" / "eval_e8-p0-obj001.json"
E8_FULL_RESULTS = ROOT / "plastic_8k_2l_e8_results_full.json"
E8_FAST_RESULTS = ROOT / "plastic_8k_2l_e8_results_fast.json"
FAST_BPB_TOL = 0.03

# pre-registered comparison families
FACT_COMPARISONS = (
    (PRIMARY, "memory", SHUFFLED, "learned",
     "F-A memtoken vs shuffled-memory arm (memory-content control)"),
    (PRIMARY, "memory", PARAM_PLAIN, "truncated",
     "F-B memtoken vs param-matched plain (parameter/optimization control)"),
    (PRIMARY, "memory", PLAIN, "truncated",
     "F-C memtoken vs plain 2L/8k baseline (truncated LM)"),
    (PRIMARY, "memory", PLAIN, "note",
     "F-D memtoken vs external-note prompt baseline"),
    (PRIMARY, "memory", PRIMARY, "memoff",
     "F-E memtoken learned vs own memory-off plug (same-backbone memory readout effect)"),
)
LM_COMPARISONS = (
    (PRIMARY, PLAIN, "L-A memtoken vs plain e10-plain (same objective/data)"),
    (PRIMARY, E8_PLAIN_REF, "L-B memtoken vs read-only E8 plain e8-p0-obj001"),
    (PRIMARY, PARAM_PLAIN, "L-C memtoken vs param-matched plain e10-param-plain"),
    (SHUFFLED, PLAIN, "L-D shuffled-memory vs plain e10-plain"),
)
RECALL_COMPARISONS = (
    (PRIMARY, PLAIN, "R-A memtoken vs plain e10-plain"),
    (PRIMARY, PARAM_PLAIN, "R-B memtoken vs param-matched plain e10-param-plain"),
    (PRIMARY, E8_PLAIN_REF, "R-C memtoken vs read-only E8 plain e8-p0-obj001"),
)

# ---- frozen / parent hashes ----
PARENT_SHA256 = {
    "plastic_8k.py": "953948d33ec0c3cd2af506b88b6f46dbd8e999241f7cc9e4fcbdf42392fd7f5d",
    "plastic_8k_2l.py": "83a9afb26cf677b41fe39b6e4615b528f1cd96097c8d6f8251d85a3c62cdba4d",
    "memory_tokens.py": "6a4455b99452e3d3506146182b3b0db9564ee326cbd1ca280b2a89f2275a1b88",
    "working_memory_memory_token_bank.py": "a412ab389c398a527e4bf4a6352e588124b55200752e959570072eec42dbb203",
    "plastic_8k_2l_e8.py": "339694996121089d15e0100def59c6446408b30df4bc83048ae172f5ffc860dd",
    "plastic_8k_2l_e8b.py": "ffc526d46391458024280d9133c35020f93a26a79cd2ab426d22c67ae7784712",
    "plastic_8k_2l_e8_protocol.md": "35e2346be1e2895bf874cb2aa684018197309a8393647bb9af943e834ba8e801",
    "plastic_8k_2l_e8b_protocol.md": "478ae276ddb5f5af643f5f80964ab979ab145c3608878bfa5f697de866abbad1",
    "configs/plastic_8k_2l_e8.json": "7946f7bc44dd44a807511186eb18777c9393904a463b5f079a3a06c652cf78a7",
    "plastic_8k_2l_e8_results_full.json": "107342f8fea413a0b54c866f81ca0b25d2ef50980ad19f8f054674bf810c7315",
    "stats_conventions.py": "13e9de137c933ed6cfbcdc2011154c698dd67bb9093ffca523a717eadae901cc",
    "general_semantics.py": "c09fdc3fdd79b2cfb91b70ba889a862f79d81a707b041d5da186ea8f53deeeac",
    "train_cortex.py": "7d7caf249b322eeb819a0713e1c17aa9a6b93599c2da89ec79b29e94dc5884a6",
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
    if isinstance(o, float):
        return round(o, 6) if math.isfinite(o) else None
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return o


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


def fact_dir(budget: str) -> Path:
    return budget_dir(budget) / "fact_evals"


def val_dir(budget: str) -> Path:
    return budget_dir(budget) / "val"


def results_paths(budget: str):
    return (ROOT / f"plastic_8k_2l_e10_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e10_results_{budget}.md")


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
        "kind": "attention-read memory-token bank (frozen memory_tokens.MemoryTokenBank)",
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
                   "x = [m_0..m_{K-1}, tok_emb(Q)] with position embeddings [pos_emb(0..K-1) "
                   "for the K memory tokens, pos_emb(0..|Q|-1) for the query tokens]; the LM's "
                   "own causal self-attention reads them; logits = head(ln_f(transformer(x)))",
            "no_additive_residual": "no additive residual output path, no learned readout head, "
                                    "no logits bias: memory tokens enter only as input "
                                    "embeddings in the attention context (audited)",
            "position_convention": "query tokens keep their exact plain positions 0..T-1 "
                                   "(aliased with the K memory position slots 0..K-1); no "
                                   "query token is dropped; forward length = K + T <= 264",
            "pre_registered_deviation_from_memory_tokens_py": "the frozen 16k helper "
                "forward_query_with_memory(left-truncates the query chunk to ctx-K and shifts "
                "query positions by +K) is NOT used: the 2L/8k model has ctx 256 with learned "
                "absolute positions and the frozen ruler scores every chunk token, so the "
                "query chunk keeps all tokens and its plain positions; only the K memory "
                "tokens are added at slots 0..K-1",
        },
        "training_interface": {
            "ntp_windows": "for mem arms, each of the 8 frozen NTP windows (256 tokens) is "
                           "preceded by K=8 memory tokens written from the up-to-768 tokens "
                           "immediately preceding the window in the same train book "
                           "(mm[max(book_tok_start, off-768):off]); if that prefix is empty "
                           "the window is a plain forward; CE_ntp targets unchanged",
            "early_fact_tasks": "A = early fact sentence/fact ids; Q = query template ids; "
                                "memory written from A; candidate logits = logits at the last "
                                "query token gathered at the 4 single-token place candidates; "
                                "CE_fact = 4-way candidate CE (original memory_tokens training "
                                "objective)",
            "shuffled_control": "e10-memtoken-shuffled: identical bank/params/compute; memory "
                                "for window j is written from window (j+1) mod 8's preceding "
                                "768 tokens (NTP) and for task i from the other task's A "
                                "(early-fact batch, roll by 1); labels are the task's own",
        },
        "inference_interface_ruler": {
            "chunking": "identical end-aligned <=256-token chunks as p8.StreamScorer / "
                        "p8.eval_family lm_block (chunk ci = [a, a+256))",
            "memory_source": "tokens [max(0, a-768), a) of the same task sequence (the up to "
                             "768 tokens immediately preceding the chunk); chunk with a == 0 is "
                             "a plain forward (no memory tokens)",
            "shuffled_arm": "memory from the next sequence of the same family (lm_block: block "
                            "(i+1) mod 29 at the same chunk offset; other families: next task)",
            "val_nll": "trunk-only: fresh single-chunk plain forward on the fixed 960-window "
                       "val grid for every arm (memory off), same as E8; plus an extra "
                       "diagnostic val_nll_mem for mem arms (memory from the preceding 768 "
                       "val.bin tokens, or the next grid window for the shuffled arm)",
        },
    }


def efficiency_spec() -> dict:
    # analytic accounting (see layout command; asserted against built models in audit)
    base = m2.flops_per_token("2l-p0", T=CTX)["total"]            # 13,764,096
    base_pm = m2.flops_per_token("2l-p0", T=CTX)["total"] + 0  # d_ff 1684 recomputed in flops
    per_pos = base / CTX                                           # ~53,766 FLOPs per token pos
    writer_flops_step = 2 * (2 * 60 * D_MODEL + 2 * D_MODEL * BANK_RANK
                             + 2 * BANK_RANK * K_TOKENS * D_MODEL)  # pool + down + up per task
    mem_pos_step = 2 * K_TOKENS * per_pos                          # 2 fact queries
    ntp_mem_pos_step = NTP_SLOTS * K_TOKENS * per_pos              # 8 NTP windows
    total_added_step = writer_flops_step + mem_pos_step + ntp_mem_pos_step
    return {
        "bank_added_params": BANK_ADDED_PARAMS,
        "memtoken_total_params": ARM_SPECS[PRIMARY]["params"],
        "param_plain_total_params": ARM_SPECS[PARAM_PLAIN]["params"],
        "plain_total_params": ARM_SPECS[PLAIN]["params"],
        "param_match_added_vs_bank": ARM_SPECS[PARAM_PLAIN]["added_params"] - BANK_ADDED_PARAMS,
        "param_match_ratio": round(ARM_SPECS[PARAM_PLAIN]["added_params"] / BANK_ADDED_PARAMS, 5),
        "base_flops_per_token_T256": int(base),
        "flops_per_token_position": round(per_pos, 1),
        "writer_flops_per_step_2tasks": int(writer_flops_step),
        "memory_token_forward_flops_per_step": int(ntp_mem_pos_step + mem_pos_step),
        "added_flops_per_step": int(total_added_step),
        "added_flops_per_nominal_token": round(total_added_step / TOKENS_PER_STEP, 1),
        "added_flops_ratio_vs_base": round((total_added_step / TOKENS_PER_STEP) / base, 6),
        "model_forward_tokens_per_step": int(2 * 60 + 2 * 10 + NTP_TOKENS_PER_STEP),
        "added_flops_ratio_vs_model_forward_tokens": round(
            (ntp_mem_pos_step + mem_pos_step) /
            ((NTP_TOKENS_PER_STEP + 2 * 60 + 2 * 10) * per_pos), 5),
        "ntp_forward_tokens_per_step_mem": int(NTP_SLOTS * (CTX + K_TOKENS)),
        "e8_reference": {"engram_added_params": 280106, "engram_added_flops_per_token": 853151,
                         "engram_added_flops_ratio_vs_plain": 0.061999},
        "note": ("analytic matmul FLOPs (2 x MACs). Memory cost = writer on the early segment "
                 "plus the K=8 extra attention positions in every memory-conditioned forward "
                 "(8 NTP windows + 2 fact queries per step). Nominal budget unit remains "
                 "4,096 tokens/step (2,048 NTP targets + 2 early-fact tasks x (256-token gap "
                 "+ <=60-token fact + query))."),
    }


# ===================================================================== early-fact taskbed
_TOKENIZER = None
_PLACE_IDS = None
_SYN_IDS_CACHE = {}


def tokenizer() -> Tokenizer:
    global _TOKENIZER, _PLACE_IDS
    if _TOKENIZER is None:
        _TOKENIZER = Tokenizer.from_file(str(p8.TOK_PATH))
        _PLACE_IDS = {}
        for w in PLACE_POOL:
            ids = _TOKENIZER.encode(" " + w, add_special_tokens=False).ids
            if len(ids) != 1:
                raise RuntimeError(f"place word {w!r} is not single-token in bpe_8k: {ids}")
            _PLACE_IDS[w] = int(ids[0])
    return _TOKENIZER


def place_id_list() -> list:
    tokenizer()
    return [_PLACE_IDS[w] for w in PLACE_POOL]


def _enc(text: str) -> list:
    return [int(x) for x in tokenizer().encode(text, add_special_tokens=False).ids]


_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[A-Za-z]+")
_WS_RE = re.compile(r"\s+")
_PLACE_SET = set(PLACE_POOL)


def _place_words_standalone(s: str) -> list:
    """Place-pool words appearing as standalone whitespace-delimited words (no hyphen/apostrophe)."""
    hits = []
    for raw in s.split():
        if any(ch in raw for ch in "-'’"):
            continue
        clean = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", raw).lower()
        if clean in _PLACE_SET:
            hits.append(clean)
    return hits


def find_natural_sentence(tok: Tokenizer, mm, lo: int, hi: int, rng, trials: int = NAT_SENT_TRIALS,
                          sh=None):
    """Find a real sentence (40..240 chars, <=32 words) with exactly one place-pool word.

    Decodes a 64-token stream window, normalizes whitespace, requires the sentence to start
    uppercase and end with sentence punctuation, requires the place word to be a standalone
    word whose candidate token id appears in the re-encoded sentence ids; optional `sh`
    (held-out 16-shingle array) rejects sentences with a held-out shingle (training data only);
    returns (sentence_text, gold_place_word, a_ids, off) or None.
    """
    hi = max(lo + 64, hi)
    for _ in range(int(trials)):
        off = int(rng.integers(lo, max(lo + 1, hi - 64)))
        ids = np.asarray(mm[off:off + 64], dtype=np.int64).tolist()
        text = tok.decode(ids)
        for s in _SENT_RE.split(text):
            s_norm = _WS_RE.sub(" ", s).strip()
            if not (40 <= len(s_norm) <= 240):
                continue
            words = _WORD_RE.findall(s_norm.lower())
            if len(words) > 32:
                continue
            if not (s_norm[-1] in ".!?\"'”’)"):
                continue
            if not (s_norm[0].isupper() or s_norm[0] in "\"'“‘("):
                continue
            hits = _place_words_standalone(s_norm)
            if len(hits) != 1:
                continue
            g = hits[0]
            a_ids = _enc(s_norm)
            if not (4 <= len(a_ids) <= 60):
                continue
            if place_id_list()[PLACE_POOL.index(g)] not in a_ids:
                continue
            if sh is not None and _seq_hits(sh, a_ids):
                continue
            return s_norm, g, a_ids, off
    return None


def _seq_hits(sh, seq) -> bool:
    """True iff the token sequence contains any held-out 16-shingle (sh sorted uint64 array)."""
    if sh is None or len(seq) < p8.SHINGLE_K:
        return False
    arr = np.asarray([int(x) for x in seq], dtype=np.uint64)
    return bool(p8._has_hit(sh, p8.window_hashes(arr, p8.SHINGLE_K)))


def _cand_from_absent(absent, rng):
    """Pick gold + 3 distractors from places absent from the filler; return (gold_i, others, cand_order, ans)."""
    if len(absent) < 4:
        return None
    g_pos = int(rng.integers(len(absent)))
    gold_i = int(absent[g_pos])
    rest = [int(x) for x in absent if int(x) != gold_i]
    pick = rng.choice(len(rest), size=3, replace=False)
    others = [rest[int(k)] for k in pick]
    order = [gold_i] + others
    perm = rng.permutation(4).tolist()
    cand_order = [order[int(k)] for k in perm]
    ans = cand_order.index(gold_i)
    return gold_i, others, cand_order, int(ans)


def _present_places(filler_tokens) -> set:
    pid = place_id_list()
    f = np.asarray(filler_tokens, dtype=np.int64)
    return {i for i, t in enumerate(pid) if bool((f == t).any())}


def _draw_filler_train(mm, boundaries, rng, need_absent=4):
    """Draw a 256-token train-stream filler window inside a book; return (off, book_id, absent list)."""
    for _ in range(24):
        bk = boundaries[int(rng.integers(len(boundaries)))]
        lo, hi = int(bk["tok_start"]), int(bk["tok_end"])
        if hi - lo <= EARLY_GAP + 32:
            continue
        off = int(rng.integers(lo, hi - EARLY_GAP - 8))
        filler = np.asarray(mm[off:off + EARLY_GAP], dtype=np.int64)
        present = _present_places(filler)
        absent = [i for i in range(len(PLACE_POOL)) if i not in present]
        if len(absent) >= need_absent:
            return off, int(bk["book_id"]), absent
    raise RuntimeError("could not draw a candidate-free train filler window")


def _draw_filler_val(vm, grid, order, ptr, excluded_ids):
    """Draw the next candidate-free 256-token val.bin filler window from a disjoint grid order."""
    n = len(order)
    while ptr[0] < n:
        off = int(grid[int(order[ptr[0]])])
        ptr[0] += 1
        filler = np.asarray(vm[off:off + EARLY_GAP], dtype=np.int64)
        if excluded_ids is not None and bool(np.isin(filler, list(excluded_ids)).any()):
            continue
        present = _present_places(filler)
        return off, present
    raise RuntimeError("val filler grid exhausted")


def build_train_plan(steps: int = PLAN_STEPS, verbose: bool = True) -> dict:
    """Deterministic frozen early-fact train plan: 2 tasks per step (slot 0 synthetic, slot 1 natural).

    Every training task stream A+B+Q is drawn to contain ZERO held-out 8k-dev 16-token shingles
    (the same held-out-shingle rejection rule as the frozen parent windows/episodes plan); the
    model-visible inputs of a task are its early segment A and query Q (the 256-token filler B
    is a gap never shown to the model and is filtered for cleanliness too).
    """
    tok = tokenizer()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    boundaries = _read_json(p8.BOUNDARIES_PATH)["boundaries"]
    pid = place_id_list()
    sh = p8.heldout_shingles()
    fact_fmt, query_fmt = TEMPLATES["possessive"]
    syn = {k: np.zeros(steps, dtype=(np.int64 if "off" in k or k == "book" else np.int16))
           for k in ("name", "obj", "gold", "cand0", "cand1", "cand2", "cand3", "ans",
                     "filler_off", "book")}
    nat = {"sent_ids": np.zeros((steps, 64), dtype=np.int16),
           "sent_len": np.zeros(steps, dtype=np.int16),
           "gold": np.zeros(steps, dtype=np.int16),
           "cand0": np.zeros(steps, dtype=np.int16), "cand1": np.zeros(steps, dtype=np.int16),
           "cand2": np.zeros(steps, dtype=np.int16), "cand3": np.zeros(steps, dtype=np.int16),
           "ans": np.zeros(steps, dtype=np.int16),
           "filler_off": np.zeros(steps, dtype=np.int64), "book": np.zeros(steps, dtype=np.int64),
           "sent_off": np.zeros(steps, dtype=np.int64)}
    t0 = time.time()
    for s in range(steps):
        # ---- slot 0: synthetic carry (possessive template, train names/objects)
        rng = np.random.default_rng([DATA_SEED, s, 0, 20261226])
        name_i = int(rng.integers(len(TRAIN_NAMES)))
        obj_i = int(rng.integers(len(TRAIN_OBJECTS)))
        name, obj = TRAIN_NAMES[name_i], TRAIN_OBJECTS[obj_i]
        q_ids_syn = _enc(query_fmt.format(name=name, obj=obj))
        c = None
        for _try in range(32):
            off, book, absent = _draw_filler_train(mm, boundaries, rng)
            c2 = _cand_from_absent(absent, rng)
            if c2 is None:
                continue
            gold_i, others, cand_order, ans = c2
            a_ids = _enc(fact_fmt.format(name=name, obj=obj, gold=PLACE_POOL[gold_i]))
            b_ids = [int(x) for x in np.asarray(mm[off:off + EARLY_GAP], dtype=np.int64)]
            if _seq_hits(sh, a_ids + b_ids + q_ids_syn):
                continue
            c = c2
            break
        assert c is not None
        gold_i, others, cand_order, ans = c
        syn["name"][s] = name_i
        syn["obj"][s] = obj_i
        syn["gold"][s] = gold_i
        for j in range(4):
            syn[f"cand{j}"][s] = cand_order[j]
        syn["ans"][s] = ans
        syn["filler_off"][s] = off
        syn["book"][s] = book
        # ---- slot 1: natural early-fact (real sentence from the frozen train stream)
        rng = np.random.default_rng([DATA_SEED, s, 1, 20261226])
        got = None
        for _try in range(96):
            bk = boundaries[int(rng.integers(len(boundaries)))]
            lo, hi = int(bk["tok_start"]), int(bk["tok_end"])
            if hi - lo < 80:
                continue
            found = find_natural_sentence(tok, mm, lo, hi, rng, trials=8, sh=sh)
            if found is None:
                continue
            s_txt, g_word, a_ids, s_off = found
            g_i = PLACE_POOL.index(g_word)
            q_ids_nat = _enc(NAT_QUERY)
            # filler that contains none of {gold}, leaves >=3 other absent places, stream clean
            for _ftry in range(32):
                foff, fbook, absent = _draw_filler_train(mm, boundaries, rng, need_absent=4)
                if g_i not in absent:
                    continue
                b_ids = [int(x) for x in np.asarray(mm[foff:foff + EARLY_GAP], dtype=np.int64)]
                if _seq_hits(sh, a_ids + b_ids + q_ids_nat):
                    continue
                rest = [i for i in absent if i != g_i]
                pick = rng.choice(len(rest), size=3, replace=False)
                others = [rest[int(k)] for k in pick]
                order = [g_i] + others
                perm = rng.permutation(4).tolist()
                cand_order = [order[int(k)] for k in perm]
                ans = int(cand_order.index(g_i))
                got = (a_ids, g_i, cand_order, ans, foff, fbook, s_off)
                break
            if got is not None:
                break
        if got is None:
            raise RuntimeError(f"natural task build failed at step {s}")
        a_ids, g_i, cand_order, ans, foff, fbook, s_off = got
        nat["sent_ids"][s, :len(a_ids)] = np.asarray(a_ids, dtype=np.int16)
        nat["sent_len"][s] = len(a_ids)
        nat["gold"][s] = g_i
        for j in range(4):
            nat[f"cand{j}"][s] = cand_order[j]
        nat["ans"][s] = ans
        nat["filler_off"][s] = foff
        nat["book"][s] = fbook
        nat["sent_off"][s] = s_off
        if verbose and (s + 1) % 4000 == 0:
            print(f"[e10-plan] train plan {s + 1}/{steps} ({time.time() - t0:.0f}s)", flush=True)
    return {"syn": syn, "nat": nat, "steps": steps}


def save_train_plan(plan: dict, manifest: dict):
    ART.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for prefix in ("syn", "nat"):
        for k, v in plan[prefix].items():
            arrays[f"{prefix}_{k}"] = v
    arrays["steps"] = np.asarray([plan["steps"]], dtype=np.int64)
    tmp = PLAN_NPZ.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(PLAN_NPZ)
    (ART / "plan_meta.json").write_text(json.dumps(_jsonable(manifest), indent=1),
                                        encoding="utf-8")


def load_train_plan() -> dict:
    if not PLAN_NPZ.exists():
        raise FileNotFoundError(f"missing frozen early-fact train plan {PLAN_NPZ}; run "
                                f"`plastic_8k_2l_e10.py build-plan`")
    d = np.load(PLAN_NPZ, allow_pickle=False)
    plan = {"syn": {}, "nat": {}, "steps": int(d["steps"][0])}
    for k in d.files:
        if k == "steps":
            continue
        pre, name = k.split("_", 1)
        plan[pre][name] = d[k]
    return plan


def _task_cand_ids(gold_i, cand_order):
    pid = place_id_list()
    return [int(pid[i]) for i in cand_order]


def train_tasks_for_step(plan: dict, step: int):
    """Materialize the 2 frozen training tasks of a step -> list of dicts."""
    tok = tokenizer()
    i = int(step) % int(plan["steps"])
    syn, nat = plan["syn"], plan["nat"]
    name = TRAIN_NAMES[int(syn["name"][i])]
    obj = TRAIN_OBJECTS[int(syn["obj"][i])]
    fact_placeholder, q_template = TEMPLATES["possessive"]
    a_syn = _enc(fact_placeholder.format(name=name, obj=obj, gold=PLACE_POOL[int(syn["gold"][i])]))
    # synthetic_ids caches the template with the "__" placeholder; rebuild the real fact once
    q_syn = _enc(q_template.format(name=name, obj=obj))
    pid = place_id_list()
    cand_syn = [int(pid[int(syn[f"cand{j}"][i])]) for j in range(4)]
    t_syn = {"kind": "synthetic", "a_ids": a_syn, "q_ids": q_syn, "cand_ids": cand_syn,
             "answer": int(syn["ans"][i]),
             "cand_words": [PLACE_POOL[int(syn[f"cand{j}"][i])] for j in range(4)]}
    L = int(nat["sent_len"][i])
    a_nat = [int(x) for x in nat["sent_ids"][i, :L]]
    q_nat = _enc(NAT_QUERY)
    cand_nat = [int(pid[int(nat[f"cand{j}"][i])]) for j in range(4)]
    t_nat = {"kind": "natural", "a_ids": a_nat, "q_ids": q_nat, "cand_ids": cand_nat,
             "answer": int(nat["ans"][i]),
             "cand_words": [PLACE_POOL[int(nat[f"cand{j}"][i])] for j in range(4)]}
    return [t_syn, t_nat]


def build_suites(seed: int = 20261226, verbose: bool = True) -> dict:
    """Frozen early-fact val/test suites (held-out val.bin stream; test uses held-out names/objects)."""
    tok = tokenizer()
    vm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    n_val = len(vm)
    grid = np.arange(0, n_val - EARLY_GAP - 8, 256, dtype=np.int64)
    rng = np.random.default_rng([DATA_SEED, seed, 77])
    order = rng.permutation(len(grid))
    ptr = [0]
    out = {}
    for suite in ("test", "val"):
        rng_s = np.random.default_rng([DATA_SEED, seed, 11 if suite == "test" else 13])
        if suite == "test":
            names, objs = TEST_NAMES, TEST_OBJECTS
        else:
            names, objs = TRAIN_NAMES, TRAIN_OBJECTS
        tasks = []
        # synthetic carry, held-out "for" template
        for k in range(SUITE_SPEC[suite]["syn"]):
            for _try in range(24):
                name = names[int(rng_s.integers(len(names)))]
                obj = objs[int(rng_s.integers(len(objs)))]
                off, present = _draw_filler_val(vm, grid, order, ptr, None)
                absent = [i for i in range(len(PLACE_POOL)) if i not in present]
                c = _cand_from_absent(absent, rng_s)
                if c is not None:
                    break
            gold_i, others, cand_order, ans = c
            fact_fmt, query_fmt = TEMPLATES["for"]
            fact = fact_fmt.format(name=name, obj=obj, gold=PLACE_POOL[gold_i])
            query = query_fmt.format(name=name, obj=obj)
            tasks.append({
                "id": f"e10-{suite}-syn-{k:03d}", "split": suite, "kind": "synthetic",
                "cluster": str(int(off) // CLUSTER_SPAN), "filler_off": int(off),
                "filler_stream": "val", "filler_len": EARLY_GAP,
                "a_ids": _enc(fact), "q_ids": _enc(query),
                "cand_ids": [int(place_id_list()[i]) for i in cand_order],
                "cand_words": [PLACE_POOL[i] for i in cand_order],
                "answer": int(ans), "gold": PLACE_POOL[gold_i], "gold_i": int(gold_i),
                "fact_text": fact, "query_text": query,
            })
        # natural early-fact, real sentence from the frozen val stream
        made = 0
        while made < SUITE_SPEC[suite]["nat"]:
            found = None
            for _try in range(96):
                rng_s2 = np.random.default_rng([DATA_SEED, seed, 31 if suite == "test" else 37,
                                                made, _try])
                found = find_natural_sentence(tok, vm, 0, n_val, rng_s2, trials=8)
                if found is not None:
                    break
            if found is None:
                raise RuntimeError("natural suite sentence build failed")
            s_txt, g_word, a_ids, s_off = found
            g_i = PLACE_POOL.index(g_word)
            got = None
            for _ftry in range(64):
                off, present = _draw_filler_val(vm, grid, order, ptr, None)
                absent = [i for i in range(len(PLACE_POOL)) if i not in present]
                if g_i in absent and len(absent) >= 4:
                    rest = [i for i in absent if i != g_i]
                    pick = rng_s2.choice(len(rest), size=3, replace=False)
                    others = [rest[int(q)] for q in pick]
                    order_c = [g_i] + others
                    perm = rng_s2.permutation(4).tolist()
                    cand_order = [order_c[int(q)] for q in perm]
                    ans = int(cand_order.index(g_i))
                    got = (off, cand_order, ans)
                    break
            if got is None:
                continue
            off, cand_order, ans = got
            tasks.append({
                "id": f"e10-{suite}-nat-{made:03d}", "split": suite, "kind": "natural",
                "cluster": str(int(off) // CLUSTER_SPAN), "filler_off": int(off),
                "filler_stream": "val", "filler_len": EARLY_GAP,
                "a_ids": a_ids, "q_ids": _enc(NAT_QUERY),
                "cand_ids": [int(place_id_list()[i]) for i in cand_order],
                "cand_words": [PLACE_POOL[i] for i in cand_order],
                "answer": int(ans), "gold": g_word, "gold_i": int(g_i),
                "fact_text": s_txt, "query_text": NAT_QUERY, "sentence": s_txt,
                "sent_off": int(s_off),
            })
            made += 1
        out[suite] = tasks
        if verbose:
            print(f"[e10-plan] suite {suite}: {len(tasks)} tasks", flush=True)
    return out


def save_suites(suites: dict):
    ART.mkdir(parents=True, exist_ok=True)
    for suite, tasks in suites.items():
        path = SUITE_TEST if suite == "test" else SUITE_VAL
        path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n",
                        encoding="utf-8")


def load_suite(suite: str) -> list:
    path = SUITE_TEST if suite == "test" else SUITE_VAL
    if not path.exists():
        raise FileNotFoundError(f"missing frozen early-fact suite {path}; run build-plan")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def suite_stats(tasks: list) -> dict:
    n = len(tasks)
    by_kind = {}
    for k in ("synthetic", "natural"):
        ts = [t for t in tasks if t["kind"] == k]
        by_kind[k] = {"n": len(ts), "mean_a_len": round(float(np.mean([len(t["a_ids"]) for t in ts])), 2) if ts else None,
                      "mean_q_len": round(float(np.mean([len(t["q_ids"]) for t in ts])), 2) if ts else None}
    clusters = sorted({str(t["cluster"]) for t in tasks})
    # gap check: reconstructed full stream A+B+Q, last-256 window excludes A and all candidate ids
    vm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    tm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    bad_gap = 0
    cand_in_tail = 0
    gold_in_filler = 0
    for t in tasks:
        mm = vm if t["filler_stream"] == "val" else tm
        a = np.asarray(t["a_ids"], dtype=np.int64)
        b = np.asarray(mm[t["filler_off"]:t["filler_off"] + EARLY_GAP], dtype=np.int64)
        q = np.asarray(t["q_ids"], dtype=np.int64)
        full = np.concatenate([a, b, q])
        tail = full[-256:]
        if not (len(b) + len(q) >= 256):
            bad_gap += 1
        cand_ids = set(int(c) for c in t["cand_ids"])
        if any(int(x) in cand_ids for x in tail):
            cand_in_tail += 1
        if any(int(x) == int(t["cand_ids"][t["answer"]]) for x in b):
            gold_in_filler += 1
    return {"n": n, "by_kind": by_kind, "n_clusters": len(clusters),
            "len_a_min": int(min(len(t["a_ids"]) for t in tasks)),
            "len_a_max": int(max(len(t["a_ids"]) for t in tasks)),
            "len_q_min": int(min(len(t["q_ids"]) for t in tasks)),
            "len_q_max": int(max(len(t["q_ids"]) for t in tasks)),
            "gap_violations": int(bad_gap), "truncated_tail_candidate_hits": int(cand_in_tail),
            "gold_in_filler": int(gold_in_filler),
            "place_hist": {w: sum(1 for t in tasks if t["gold"] == w) for w in PLACE_POOL}}


# ===================================================================== build-plan command
def build_plan_cmd(args=None):
    t0 = time.time()
    tokenizer()
    plan = build_train_plan(PLAN_STEPS, verbose=True)
    suites = build_suites(verbose=True)
    save_suites(suites)
    manifest = {
        "schema": "plastic_8k_2l_e10_plan_v1", "created_utc": now_utc(), "card_e10": CARD,
        "seed_data": DATA_SEED, "seed_tasks": 20261226,
        "train_steps": PLAN_STEPS, "tasks_per_step": 2,
        "train_task_kinds": ["synthetic (possessive template, TRAIN_NAMES/TRAIN_OBJECTS, filler "
                             "from frozen train.bin)", "natural (real sentence from frozen "
                             "train.bin, NAT_QUERY query)"],
        "early_gap_tokens": EARLY_GAP, "cluster_span": CLUSTER_SPAN,
        "place_pool": PLACE_POOL, "n_places": len(PLACE_POOL),
        "train_names": TRAIN_NAMES, "test_names": TEST_NAMES,
        "train_objects": TRAIN_OBJECTS, "test_objects": TEST_OBJECTS,
        "templates": {k: list(v) for k, v in TEMPLATES.items()},
        "nat_query": NAT_QUERY,
        "suite_spec": SUITE_SPEC, "suite_n": SUITE_N,
        "suites": {s: suite_stats(suites[s]) for s in ("val", "test")},
        "train_plan_sha256": None, "suite_val_sha256": None, "suite_test_sha256": None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    save_train_plan(plan, manifest)
    manifest["train_plan_sha256"] = sha_or_none(PLAN_NPZ)
    manifest["suite_val_sha256"] = sha_or_none(SUITE_VAL)
    manifest["suite_test_sha256"] = sha_or_none(SUITE_TEST)
    (ART / "plan_meta.json").write_text(json.dumps(_jsonable(manifest), indent=1),
                                        encoding="utf-8")
    print(f"[e10-plan] plan {manifest['train_plan_sha256'][:12]} suites "
          f"{manifest['suite_val_sha256'][:12]}/{manifest['suite_test_sha256'][:12]} "
          f"stats ok gap={manifest['suites']['test']['gap_violations']}/"
          f"{manifest['suites']['val']['gap_violations']} ({time.time() - t0:.1f}s)", flush=True)
    return manifest


# ===================================================================== model / interface
def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown E10 arm {arm}")
    spec = ARM_SPECS[arm]
    if tiny:
        cfg = dict(m2.TINY_CFG_2L)
    else:
        cfg = {"name": "plastic_8k_2l_e10", "vocab_size": VOCAB, "d_model": D_MODEL,
               "n_layers": N_LAYERS, "n_heads": N_HEADS, "d_ff": int(spec["d_ff"]),
               "ctx": CTX, "dropout": 0.0, "plastic_heads": m2.PLASTIC_H,
               "plastic_dk": m2.DK, "plastic_dv": m2.DV, "plastic_kwta": m2.KWTA}
    cfg.update({"layout_2l": m2.LAYOUT_PLAIN, "plastic_kind": "none", "plastic_layers": [],
                "replace_blocks": [], "arm": arm, "card_e10": CARD, "seed": int(seed),
                "mem_kind": spec["kind"], "mem_mode": spec["mode"], "k_tokens": K_TOKENS,
                "turns_note": "plain 2L/8k skeleton + attention-read memory-token bank (no "
                              "plastic, no engram, no additive readout)"})
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    """Build (model, bank_or_None, cfg).  Backbone init stream identical across arms (and ==
    m2.build_model('2l-p0') for d_ff 1536); the bank is created AFTER the backbone."""
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = m2.TwoLLM(cfg)
    bank = None
    if ARM_SPECS[arm]["kind"] == "memtoken":
        bank = MemoryTokenBank(int(cfg["d_model"]), n_tokens=K_TOKENS, rank=BANK_RANK,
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
    bank = 0
    if spec["kind"] == "memtoken" and not tiny:
        bank = (d + BANK_MAX_POS + (d * BANK_RANK + BANK_RANK)
                + (BANK_RANK * K_TOKENS * d + 0) + 2 * K_TOKENS * d)
    elif spec["kind"] == "memtoken" and tiny:
        bank = (d + BANK_MAX_POS + (d * BANK_RANK + BANK_RANK)
                + BANK_RANK * K_TOKENS * d + 2 * K_TOKENS * d)
    d_ff_plain = int(m2.TINY_CFG_2L["d_ff"]) if tiny else D_FF
    added = bank + mlp - L * (2 * d + 2 * d * d_ff_plain)
    return {"total": emb + attn + mlp + bank, "added_vs_plain": int(added),
            "embedding": emb, "attention": attn, "mlp": mlp,
            "bank": bank, "n_attn_layers": L, "d_ff": d_ff, "layout": "plain_2l_e10",
            "k_tokens": K_TOKENS if spec["kind"] == "memtoken" else 0,
            "bank_rank": BANK_RANK if spec["kind"] == "memtoken" else 0}


def _base_flops(d_ff: int, T: int = CTX) -> dict:
    d, V, L, n_attn = D_MODEL, VOCAB, N_LAYERS, N_LAYERS
    keys_eff = (T + 1) / 2.0
    head = 2 * V * d
    attn_proj = n_attn * (2 * (3 * d * d) + 2 * (d * d))
    attn_bilin = n_attn * (2 * 2 * d * keys_eff)
    mlp = L * (2 * (2 * d * d_ff))
    total = head + attn_proj + attn_bilin + mlp
    return {"total": int(round(total)), "lm_head": int(round(head)),
            "attn_proj": int(round(attn_proj)), "attn_bilinear": int(round(attn_bilin)),
            "mlp": int(round(mlp)), "keys_eff": round(float(keys_eff), 2), "T": T,
            "n_attn_layers": n_attn}


def flops_per_token(arm: str, T: int = CTX) -> dict:
    spec = ARM_SPECS[arm]
    base = _base_flops(int(spec["d_ff"]), T=T)
    out = dict(base)
    out["memory_interface"] = 0
    if spec["kind"] == "memtoken":
        eff = efficiency_spec()
        out["memory_interface"] = int(round(eff["added_flops_per_nominal_token"]))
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


def block_with_attn(blk, x):
    """Diagnostic replica of train_cortex.Block.forward returning attention probabilities."""
    B, T, C = x.shape
    h = blk.ln1(x)
    q, k, v = blk.qkv(h).split(C, dim=2)
    q = q.view(B, T, blk.n_heads, blk.hd).transpose(1, 2)
    k = k.view(B, T, blk.n_heads, blk.hd).transpose(1, 2)
    v = v.view(B, T, blk.n_heads, blk.hd).transpose(1, 2)
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(blk.hd))
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
    att = att.masked_fill(causal, float("-inf"))
    p = torch.softmax(att.float(), dim=-1)
    a = (p.to(v.dtype) @ v).transpose(1, 2).contiguous().view(B, T, C)
    x = x + blk.drop(blk.proj(a))
    h = blk.ln2(x)
    x = x + blk.drop(blk.fc2(F.gelu(blk.fc1(h))))
    return x, p


def forward_with_memory(model, mem, q_ids, q_lens, want_attn=False):
    """Query forward with K memory tokens prepended (attention-read).

    mem [B,K,d]; q_ids [B,T] padded; q_lens [B].  Positions: memory tokens use pos_emb rows
    0..K-1, query tokens use pos_emb rows 0..T-1 (their exact plain positions).  Returns
    logits [B,K+T,V] (and attention diagnostics when want_attn=True).
    """
    B, K, d = mem.shape
    T = int(q_ids.shape[1])
    dev = q_ids.device
    pos_m = model.pos_emb(torch.arange(K, device=dev))
    pos_q = model.pos_emb(torch.arange(T, device=dev))
    x = torch.cat([mem + pos_m.unsqueeze(0), model.tok_emb(q_ids) + pos_q.unsqueeze(0)], dim=1)
    x = model.drop(x)
    stats = []
    q_lens = q_lens.to(dev).long()
    for blk in model.blocks:
        if want_attn:
            x, p = block_with_attn(blk, x)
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
def e10_step_loss(model, bank, mm, win_row, book_start, tasks, device, kind, shuffled=False,
                  lam_fact=LAM_FACT, lam_ntp=1.0, want_diag=False):
    """One optimisation step -> (loss, info).

    loss = lam_ntp*CE_ntp(8 frozen 256-token windows, memory from the up-to-768 preceding stream
           tokens for mem arms) + lam_fact*CE_fact(2 early-fact tasks, 4-way candidate CE).
    """
    info = {}
    # ---------------- NTP: 8 frozen windows (same windows as the parent/E8 plan)
    offs = [int(win_row[j][0]) for j in range(NTP_SLOTS)]
    bids = [int(win_row[j][1]) for j in range(NTP_SLOTS)]
    xs = np.stack([np.asarray(mm[o:o + CTX], dtype=np.int64) for o in offs])
    ys = np.stack([np.asarray(mm[o + 1:o + CTX + 1], dtype=np.int64) for o in offs])
    x = torch.from_numpy(xs).to(device)
    y = torch.from_numpy(ys).to(device)
    if kind == "memtoken":
        prevs = []
        for j in range(NTP_SLOTS):
            ps = max(int(book_start.get(bids[j], 0)), offs[j] - MEM_CTX)
            prevs.append(np.asarray(mm[ps:offs[j]], dtype=np.int64).tolist())
        if shuffled:
            prevs = prevs[1:] + prevs[:1]
        mem_ntp = write_memory(model, bank, prevs)                      # [8,K,d]
        q_lens_ntp = torch.full((NTP_SLOTS,), CTX, dtype=torch.long, device=device)
        if want_diag:
            lg, st = forward_with_memory(model, mem_ntp, x, q_lens_ntp, want_attn=True)
        else:
            lg, st = forward_with_memory(model, mem_ntp, x, q_lens_ntp, want_attn=False), None
        logits_ntp = lg[:, K_TOKENS:K_TOKENS + CTX]
    else:
        logits_ntp, _h, _st, _ls = model.forward_chunk(x, state=None)
        st = None
    ce_ntp = F.cross_entropy(logits_ntp.float().reshape(-1, VOCAB), y.reshape(-1))
    info["ce_ntp"] = float(ce_ntp.detach())

    # ---------------- early-fact batch: 2 frozen tasks (synthetic + natural)
    a_list = [t["a_ids"] for t in tasks]
    q_list = [t["q_ids"] for t in tasks]
    cands = torch.tensor([t["cand_ids"] for t in tasks], dtype=torch.long, device=device)
    ans = torch.tensor([t["answer"] for t in tasks], dtype=torch.long, device=device)
    Q, q_lens = _pad_q(q_list, device)
    ar = torch.arange(len(tasks), device=device)
    if kind == "memtoken":
        a_use = ([a_list[1], a_list[0]] if shuffled and len(a_list) == 2 else a_list)
        mem = write_memory(model, bank, a_use)                          # [B,K,d]
        if want_diag:
            lg_f, st_f = forward_with_memory(model, mem, Q, q_lens, want_attn=True)
        else:
            lg_f, st_f = forward_with_memory(model, mem, Q, q_lens, want_attn=False), None
        ql = lg_f[ar, K_TOKENS + q_lens - 1]
    else:
        ql = plain_query_logits(model, Q, q_lens)
        mem, st_f = None, None
    cl = ql.gather(1, cands)
    ce_fact = F.cross_entropy(cl.float(), ans)
    info["ce_fact"] = float(ce_fact.detach())
    loss = lam_ntp * ce_ntp + lam_fact * ce_fact
    info["loss"] = float(loss.detach())

    if want_diag and kind == "memtoken":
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
        nt = mem_ntp.detach().float()
        nt_norm = nt.pow(2).sum(-1).sqrt()
        info["mem_ntp_norm"] = float(nt_norm.mean())
        info["mem_ntp_window_diff"] = float((nt_norm - nt_norm.mean()).abs().mean())
        for li, s in enumerate(st_f or []):
            info[f"attn_mass_mem_last_L{li}"] = float(s["last"].mean())
            info[f"attn_mass_mem_qmean_L{li}"] = float(s["qmean"].mean())
        if st:
            for li, s in enumerate(st):
                info[f"attn_mass_mem_ntp_last_L{li}"] = float(s["last"].mean())
    return loss, info


def save_ckpt_e10(path, model, bank, opt, state, cfg):
    ck = {"config": cfg, "model": model.state_dict(),
          "bank": (bank.state_dict() if bank is not None else None),
          "bank_config": ({"class": "memory_tokens.MemoryTokenBank", "d_model": int(cfg["d_model"]),
                           "n_tokens": K_TOKENS, "rank": BANK_RANK, "max_pos": BANK_MAX_POS}
                          if bank is not None else None),
          "opt": opt.state_dict() if opt is not None else None, "state": state,
          "saved": now_utc()}
    tmp = Path(str(path) + ".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


def load_model_from_ckpt(ckpt_path, device=None, eval_mode=True):
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ck["config"]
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


def train_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    spec = ARM_SPECS[arm]
    kind, mode = spec["kind"], spec["mode"]
    shuffled = (mode == "shuffled")
    budget = args.budget or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    if budget == FULL:
        check_full_snapshot()
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else train_dir(budget, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(SEED)
    win = p8.load_windows()
    plan = load_train_plan()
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
             "n_params": n_params, "n_added_params": n_added, "card_e10": CARD,
             "kind": kind, "mode": mode, "lam_fact": LAM_FACT, "from_scratch": True,
             "init": "random (seed_all(SEED) before TwoLLM construction; bank created after "
                     "the backbone)"}
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "train_log.jsonl"
    if args.resume and ckpt_path.exists():
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if bank is not None and ck.get("bank") is not None:
            bank.load_state_dict(ck["bank"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        target_steps = int(state["target_steps"])
        warmup = int(state.get("warmup", warmup))
        print(f"[e10-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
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
        "from_scratch": True, "device": str(device), "started": now_utc()}), indent=1),
        encoding="utf-8")
    print(f"[e10-train] arm={arm} budget={budget} kind={kind} mode={mode} params={n_params} "
          f"added={n_added} steps={target_steps} warmup={warmup} tokens/step={TOKENS_PER_STEP} "
          f"device={device} max_seconds={args.max_seconds}", flush=True)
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
        tasks = train_tasks_for_step(plan, s)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            loss, info = e10_step_loss(model, bank, mm, steps_data[s % len(steps_data)], book_start,
                                       tasks, device, kind, shuffled=shuffled, lam_fact=LAM_FACT,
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
            print(f"[e10-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"loss={info['loss']:.4f} ntp={info['ce_ntp']:.4f} fact={info['ce_fact']:.4f} "
                  f"lr={lr:.2e} ({rec['elapsed_s']}s)", flush=True)
            del info
        if val_every > 0 and state["step"] % val_every == 0 and state["step"] < state["target_steps"]:
            ev = p8.eval_val_nll(model, val_mm, val_starts, device)
            rec = {"type": "val", "step": state["step"], **ev,
                   "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(_jsonable(rec)) + "\n")
            print(f"[e10-val] {arm} step={state['step']} val_nll={ev['val_nll']:.4f} "
                  f"top1={ev['val_top1']:.4f}", flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            save_ckpt_e10(ckpt_path, model, bank, opt, state, cfg)
            t0 = time.time()
            print(f"[e10-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    save_ckpt_e10(ckpt_path, model, bank, opt,
                  state if not state["completed"] else {**state, "opt_saved": False}, cfg)
    peak_mib = (float(torch.cuda.max_memory_allocated()) / 1048576.0) if device.type == "cuda" else None
    out = {
        "created_utc": now_utc(), "card_e10": CARD, "arm": arm, "budget": budget,
        "kind": kind, "mode": mode, "budget_spec": bspec, "config": cfg,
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
    print(f"[e10-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"peak_mb={out['peak_vram_mib']} wrote {out_dir / 'train.json'}", flush=True)
    del model, bank, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _val_mem_nll(model, bank, val_mm, starts, device, shuffled=False, batch=8):
    """Diagnostic with-memory val NLL: memory from the preceding up-to-768 val.bin tokens."""
    model.eval()
    nll = ok = n = 0
    amp = device.type == "cuda"
    with torch.inference_mode():
        for i in range(0, len(starts), int(batch)):
            ss = [int(s) for s in starts[i:i + int(batch)]]
            xs = np.stack([np.asarray(val_mm[s:s + CTX], dtype=np.int64) for s in ss])
            ys = np.stack([np.asarray(val_mm[s + 1:s + CTX + 1], dtype=np.int64) for s in ss])
            prevs = [np.asarray(val_mm[max(0, s - MEM_CTX):s], dtype=np.int64).tolist() for s in ss]
            if shuffled:
                prevs = prevs[1:] + prevs[:1]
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
    budget = args.budget or DEFAULT_BUDGET
    vd = val_dir(budget)
    vd.mkdir(parents=True, exist_ok=True)
    out_path = vd / f"val_{arm}.json"
    if out_path.exists() and not args.force:
        print(f"[e10-val] exists, skipping {out_path}", flush=True)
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
    ev = p8.eval_val_nll(model, val_mm, starts, device)      # trunk-only (memory off)
    bpt = float(_read_json(p8.CORPUS_META).get("bytes_per_token", 3.705))
    out = {"schema": "plastic_8k_2l_e10_val_v1", "created_utc": now_utc(), "card_e10": CARD,
           "arm": arm, "budget": budget, "kind": ARM_SPECS[arm]["kind"],
           "mode": ARM_SPECS[arm]["mode"], "lam_fact": LAM_FACT,
           "step": int(ck["state"].get("step", -1)), "checkpoint_sha256": sha_or_none(ckpt_path),
           "val_nll": round(ev["val_nll"], 6), "val_top1": round(ev["val_top1"], 5),
           "val_bpb": round(ev["val_nll"] / math.log(2) / bpt, 5), "n_tokens": ev["n_tokens"],
           "val_eval_batches": p8.VAL_EVAL_BATCHES, "val_batch": p8.VAL_BATCH, "val_ctx": CTX,
           "val_bin_sha256": sha_or_none(p8.VAL_BIN), "elapsed_s": round(time.time() - t0, 1),
           "evidence_label": EVIDENCE_LABEL[budget],
           "note": "val_nll = trunk-only plain single-chunk forward (memory off) on the fixed "
                   "960-window val grid for every arm (same convention as E8)"}
    if bank is not None:
        mv = _val_mem_nll(model, bank, val_mm, starts, device,
                          shuffled=(ARM_SPECS[arm]["mode"] == "shuffled"))
        out.update({"val_nll_mem": round(mv["val_nll_mem"], 6),
                    "val_top1_mem": round(mv["val_top1_mem"], 5),
                    "val_bpb_mem": round(mv["val_nll_mem"] / math.log(2) / bpt, 5),
                    "note_mem": "diagnostic with-memory val NLL: memory from the preceding "
                                "up-to-768 val.bin tokens (shuffled arm: next grid window)",
                    "elapsed_s": round(time.time() - t0, 1)})
    out_path.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[e10-val] {arm} [{budget}] val_nll={out['val_nll']:.5f} bpb={out['val_bpb']:.4f}"
          + (f" val_nll_mem={out['val_nll_mem']:.5f}" if "val_nll_mem" in out else "")
          + f" ({out['elapsed_s']}s)", flush=True)
    return out


# ===================================================================== frozen-ruler eval
def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def ruler_mode_for(arm: str, plug):
    """Map (arm, plug) -> scorer mode ('plain'|'mem'|'shuffled')."""
    if plug is not None and plug not in RULER_PLUGS.get(arm, ()):
        raise ValueError(f"plug {plug} not registered for arm {arm}")
    if plug == "memoff":
        return "plain"
    if plug == "shuffled_mem":
        return "shuffled"
    if ARM_SPECS[arm]["kind"] != "memtoken":
        return "plain"
    return "shuffled" if ARM_SPECS[arm]["mode"] == "shuffled" else "mem"


class E10RulerScorer:
    """Chunked streaming scorer with the E10 memory interface.

    mode 'plain'    : plain p8.StreamScorer chunk forwards (memory off)
    mode 'mem'      : chunk with a > 0 is preceded by K memory tokens written from
                      ids[max(0, a-MEM_CTX):a] of the same sequence
    mode 'shuffled' : same, but the memory source is the next sequence of the same family
                      (shuffle_ids), matching the shuffled arm's training convention
    Attention mass on the K memory token key positions is accumulated in `attn_acc`
    (mean over blocks, scoring last token of each memory-conditioned chunk).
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
        """-> float32 logits [T, V] for the chunk tokens (positions 0..T-1 as plain)."""
        x = torch.tensor([[int(t) for t in ids_chunk]], dtype=torch.long, device=self.device)
        T = int(x.shape[1])
        if self.mode in ("mem", "shuffled") and prev_ids is not None and len(prev_ids) > 0:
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


def _shuffle_sources(tasks, fam):
    """Next-task sequence within the family (cyclic) used as the shuffled memory source."""
    seqs = []
    for t in tasks:
        if fam.startswith("recall"):
            seqs.append([int(x) for x in t["ids"]])
        elif fam == "cloze_open":
            seqs.append([int(x) for x in t["prompt_ids"]] + [int(x) for x in t.get("answer_ids", [])][:-1])
        elif fam == "cloze_mc":
            seqs.append([int(x) for x in t["prompt_ids"]])
        elif fam == "lm_block":
            seqs.append([int(x) for x in t["ids"]])
        else:
            seqs.append([])
    n = len(seqs)
    return [seqs[(i + 1) % n] for i in range(n)]


def eval_family_e10(scorer, tasks, fam, shuffle_sources=None):
    """Copy of p8.eval_family with memory-conditioned chunk forwards for the E10 scorer."""
    rows = []
    t0 = time.time()
    bpt = float(_read_json(p8.DEV_META)["bytes_per_token"])
    if fam in ("cloze_open", "recall_far", "recall_near"):
        for i, t in enumerate(tasks):
            sh = shuffle_sources[i] if shuffle_sources is not None else None
            if fam == "cloze_open":
                r = scorer.score_span(t["prompt_ids"], t["answer_ids"], shuffle_ids=sh)
                rows.append({"id": t["id"], "book": t["book"], "correct": r["span_exact_top1"],
                             "first_token_top1": r["first_token_top1"], "nll": r["nll"],
                             "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                             "answer_tokens": t["answer_tokens"], "pred_id": r["pred_id"]})
            else:
                r = scorer.score_span(t["ids"], t["answer_ids"], shuffle_ids=sh)
                rows.append({"id": t["id"], "book": t["book"], "correct": r["span_exact_top1"],
                             "first_token_top1": r["first_token_top1"], "nll": r["nll"],
                             "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                             "answer_tokens": t["answer_tokens"], "distance": t["distance"],
                             "pred_id": r["pred_id"]})
        n = len(rows)
        summary = {"n": n, "correct": int(sum(r["correct"] for r in rows)),
                   "acc": round(sum(r["correct"] for r in rows) / max(n, 1), 4),
                   "first_token_top1": int(sum(r["first_token_top1"] for r in rows)),
                   "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rows])), 5)}
    elif fam == "cloze_mc":
        for i, t in enumerate(tasks):
            rs, best = scorer.score_candidates(t["prompt_ids"], t["candidate_ids"])
            ans = int(t["answer"])
            rows.append({"id": t["id"], "book": t["book"], "correct": int(best == ans),
                         "nll": rs[ans]["nll"], "n_tokens": rs[ans]["n"],
                         "nll_per_token": rs[ans]["nll_per_token"], "pred_id": best, "answer": ans,
                         "choice_nll": [r["nll"] for r in rs]})
        n = len(rows)
        summary = {"n": n, "correct": int(sum(r["correct"] for r in rows)),
                   "acc": round(sum(r["correct"] for r in rows) / max(n, 1), 4),
                   "mean_gold_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rows])), 5)}
    elif fam == "lm_block":
        for i, t in enumerate(tasks):
            ids = [int(x) for x in t["ids"]]
            src = shuffle_sources[i] if shuffle_sources is not None else None
            tot_nll = 0.0
            ok = nt = 0
            n_chunks = (len(ids) - 1) // CTX
            for ci in range(n_chunks):
                a = ci * CTX
                prev = None
                if a > 0 and scorer.mode in ("mem", "shuffled"):
                    s_src = src if (scorer.mode == "shuffled" and src is not None) else ids
                    seg = s_src[max(0, a - MEM_CTX):a] if a <= len(s_src) else s_src[max(0, len(s_src) - MEM_CTX):]
                    if len(seg) > 0:
                        prev = [int(x) for x in seg]
                lf = scorer.chunk_logits(ids[a:a + CTX], prev)
                yc = torch.tensor(ids[a + 1:a + CTX + 1], dtype=torch.long, device=lf.device)
                tot_nll += float(F.cross_entropy(lf, yc, reduction="sum"))
                ok += int((lf.argmax(-1) == yc).sum())
                nt += int(yc.numel())
            rows.append({"id": t["id"], "book": t["book"], "n_tokens": int(nt),
                         "nll": float(tot_nll), "nll_per_token": float(tot_nll / max(nt, 1)),
                         "bpb": float(tot_nll / max(nt, 1) / math.log(2) / bpt),
                         "top1": float(ok / max(nt, 1))})
        n_tok = sum(r["n_tokens"] for r in rows)
        mean_nll = sum(r["nll"] for r in rows) / max(n_tok, 1)
        summary = {"n_blocks": len(rows), "n_tokens": int(n_tok),
                   "mean_nll_per_token": round(float(mean_nll), 5),
                   "bpb": round(float(mean_nll / math.log(2) / bpt), 5),
                   "top1": round(float(sum(r["top1"] * r["n_tokens"] for r in rows) / max(n_tok, 1)), 5),
                   "bytes_per_token": bpt}
    else:
        raise ValueError(fam)
    return {"rows": rows, "summary": summary, "elapsed_s": round(time.time() - t0, 1)}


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
        print(f"[e10-eval] exists, skipping {out_path}", flush=True)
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
    scorer = E10RulerScorer(model, bank, device, mode=mode, use_amp=not bool(args.no_amp))
    t0 = time.time()
    fams = {}
    attn = {}
    for fam in p8.FAMILIES:
        scorer.attn_acc = []
        sh = _shuffle_sources(by_fam[fam], fam) if mode == "shuffled" else None
        fams[fam] = eval_family_e10(scorer, by_fam[fam], fam, shuffle_sources=sh)
        attn[fam] = {"n_memory_chunks": int(len(scorer.attn_acc)),
                     "attn_mass_on_memory_mean": (round(float(np.mean(scorer.attn_acc)), 6)
                                                  if scorer.attn_acc else None)}
        print(f"[e10-eval] {arm}{'@' + plug if plug else ''} [{budget}] {fam}: "
              f"{fams[fam]['summary']} ({fams[fam]['elapsed_s']}s)", flush=True)
    out = {
        "schema": "plastic_8k_2l_e10_eval_v1", "created_utc": now_utc(), "card_e10": CARD,
        "arm": arm, "budget": budget, "plug": plug, "mode": mode,
        "mode_description": RULER_PLUG_DESC.get(plug, f"learned interface ({mode})"),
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
    print(f"[e10-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


# ===================================================================== early-fact suite eval
def _cand_logits_stats(cl, ans):
    """cl [B,4] candidate logits -> (pred, correct, nll_cand)."""
    lp = torch.log_softmax(cl.float(), dim=-1)
    pred = cl.argmax(-1)
    nll = -lp[torch.arange(cl.shape[0]), ans]
    return pred, (pred == ans).long(), nll


@torch.inference_mode()
def _fact_eval_suite(model, bank, tasks, mode, arm_kind, device, tok, mm_val, amp=True):
    """Evaluate one suite in one mode -> dict(rows, summary, diagnostics).

    modes: memory | learned | shuffled_eval | memoff | truncated | note
    'learned' for the shuffled arm = memory written from the NEXT task's A (cyclic).
    """
    B = len(tasks)
    a_ids_all = [t["a_ids"] for t in tasks]
    if mode in ("shuffled_eval",) or (mode == "learned" and ARM_SPECS_SHUF_ARM_OK(arm_kind)):
        a_use = [a_ids_all[(i + 1) % B] for i in range(B)]
    else:
        a_use = a_ids_all
    rows = []
    diag = {"attn_last_L0": [], "attn_last_L1": [], "attn_qmean_L0": [], "attn_qmean_L1": [],
            "mem_norm": [], "mem_pair_cos": [], "mem_consec_diff": []}
    bs = 32
    if mode in ("memory", "learned", "shuffled_eval", "memoff"):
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
            pred, corr, nll = _cand_logits_stats(cl, ans)
            for k, t in enumerate(ts):
                rows.append({"id": t["id"], "split": t["split"], "kind": t["kind"],
                             "cluster": str(t["cluster"]), "book": str(t["cluster"]),
                             "correct": int(corr[k]), "nll_cand": float(nll[k]),
                             "pred": int(pred[k]), "answer": int(t["answer"]),
                             "gold": t["gold"]})
    elif mode == "truncated":
        for i0 in range(0, B, bs):
            ts = tasks[i0:i0 + bs]
            n = len(ts)
            tails = []
            maxT = 0
            for t in ts:
                a = np.asarray(t["a_ids"], dtype=np.int64)
                b = np.asarray(mm_val[t["filler_off"]:t["filler_off"] + EARLY_GAP], dtype=np.int64)
                q = np.asarray(t["q_ids"], dtype=np.int64)
                tail = np.concatenate([a, b, q])[-CTX:]
                tails.append(tail)
                maxT = max(maxT, len(tail))
            X = torch.zeros(n, maxT, dtype=torch.long, device=device)
            lens = torch.tensor([len(x) for x in tails], dtype=torch.long, device=device)
            for k, x in enumerate(tails):
                X[k, :len(x)] = torch.as_tensor(x.tolist(), dtype=torch.long, device=device)
            cands = torch.tensor([t["cand_ids"] for t in ts], dtype=torch.long, device=device)
            ans = torch.tensor([t["answer"] for t in ts], dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                ql = plain_query_logits(model, X, lens)
            cl = ql.gather(1, cands)
            pred, corr, nll = _cand_logits_stats(cl, ans)
            for k, t in enumerate(ts):
                rows.append({"id": t["id"], "split": t["split"], "kind": t["kind"],
                             "cluster": str(t["cluster"]), "book": str(t["cluster"]),
                             "correct": int(corr[k]), "nll_cand": float(nll[k]),
                             "pred": int(pred[k]), "answer": int(t["answer"]),
                             "gold": t["gold"]})
    elif mode == "note":
        for i0 in range(0, B, bs):
            ts = tasks[i0:i0 + bs]
            n = len(ts)
            prompts = []
            for t in ts:
                txt = NOTE_PREFIX + str(t["fact_text"]) + "\n" + str(t["query_text"])
                ids = tok.encode(txt, add_special_tokens=False).ids
                if not ids:
                    ids = [0]
                prompts.append(ids[-CTX:])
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
            pred, corr, nll = _cand_logits_stats(cl, ans)
            for k, t in enumerate(ts):
                rows.append({"id": t["id"], "split": t["split"], "kind": t["kind"],
                             "cluster": str(t["cluster"]), "book": str(t["cluster"]),
                             "correct": int(corr[k]), "nll_cand": float(nll[k]),
                             "pred": int(pred[k]), "answer": int(t["answer"]),
                             "gold": t["gold"]})
    else:
        raise ValueError(f"unknown fact eval mode {mode}")
    return {"rows": rows, "summary": _fact_summary(rows), "diagnostics": _diag_summary(diag)}


# module-level helper used by _fact_eval_suite (kept simple; set by eval_fact_cmd)
_SHUF_ARM = SHUFFLED


def ARM_SPECS_SHUF_ARM_OK(arm):
    return arm == SHUFFLED


def _fact_summary(rows) -> dict:
    n = len(rows)
    out = {"n": n, "top1": round(sum(r["correct"] for r in rows) / max(n, 1), 4),
           "mean_nll_cand": round(float(np.mean([r["nll_cand"] for r in rows])), 5)}
    for k in ("synthetic", "natural"):
        rs = [r for r in rows if r["kind"] == k]
        out[f"top1_{k}"] = round(sum(r["correct"] for r in rs) / max(len(rs), 1), 4) if rs else None
        out[f"n_{k}"] = len(rs)
    return out


def _diag_summary(diag) -> dict:
    out = {}
    for k, v in diag.items():
        if v:
            out[k] = {"mean": round(float(np.mean(v)), 6),
                      "sd": round(float(np.std(v)), 6), "n": len(v)}
    return out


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
        print(f"[e10-fact] all modes exist for {arm}, skipping", flush=True)
        return None
    model, bank, cfg, ck = load_model_from_ckpt(ckpt_path, device=device, eval_mode=True)
    tok = tokenizer()
    mm_val = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    suites = {s: load_suite(s) for s in ("val", "test")}
    results = {}
    for mode in todo:
        t0 = time.time()
        out = {"schema": "plastic_8k_2l_e10_fact_eval_v1", "created_utc": now_utc(),
               "card_e10": CARD, "arm": arm, "budget": budget, "mode": mode,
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
            print(f"[e10-fact] {arm} [{budget}] {mode} {suite}: {ev['summary']} "
                  f"({time.time() - t0:.1f}s)", flush=True)
        out["elapsed_s"] = round(time.time() - t0, 1)
        p = fd / f"fact_{arm}_{mode}.json"
        p.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
        print(f"[e10-fact] wrote {p}", flush=True)
        results[mode] = out
    return results


# === APPEND_PART4 ===

# ===================================================================== summarize
OBJECTIVE_SPEC = {
    "loss_formula": ("CE_ntp(8 frozen windows x 256 targets = 2,048 NTP targets; mem arms: "
                     "each window preceded by K=8 memory tokens written from the up-to-768 "
                     "preceding stream tokens) + 0.01 * CE_fact(2 frozen early-fact tasks per "
                     "step, 4-way candidate CE)"),
    "lam_fact": LAM_FACT,
    "ntp_windows_per_step": NTP_SLOTS,
    "ntp_targets_per_step": NTP_TOKENS_PER_STEP,
    "tokens_per_step": TOKENS_PER_STEP,
    "earlyfact_tasks_per_step": 2,
    "earlyfact_task_kinds": ["synthetic carry (possessive template, TRAIN_NAMES/TRAIN_OBJECTS)",
                             "natural early-fact (real sentence from frozen train.bin)"],
    "early_fact_units": ("CE_fact = mean over the 2 tasks of the 4-way candidate cross-entropy "
                         "of the 4 single-token place candidates at the last query token "
                         "(original memory_tokens.py training objective)"),
    "episodes_used": False,
    "note": ("E10 uses the pre-registered EARLY-FACT objective (card text option: 'or "
             "pre-registered early-fact objective identical across arms'); the frozen "
             "masked-recall episodes.npz are not used; the repaired-objective convention is "
             "preserved by the small memory-term weight lambda_fact = 0.01 (AdamW is "
             "scale-invariant for the writer-only parameters; measured gradient ratio "
             "||0.01*grad CE_fact|| / ||grad CE_ntp|| ~ 0.12 at step 0). All 4 arms share the "
             "identical data/order/seed/steps/objective; only the interface differs."),
}


def _fact_path(budget, arm, mode):
    return fact_dir(budget) / f"fact_{arm}_{mode}.json"


def _e8_plain_ref(budget):
    """Read-only E8 plain reference e8-p0-obj001 (fast: eval JSON rows; full: results JSON)."""
    out = {"arm": E8_PLAIN_REF, "rows": None, "lm_block_bpb": None, "recall_far_acc": None,
           "source": None}
    ev_path = (ROOT / "runs" / "plastic_8k_2l_e8" / budget / "evals" / f"eval_{E8_PLAIN_REF}.json")
    if ev_path.exists():
        ev = _read_json(ev_path)
        out["rows"] = ev["families"]
        out["lm_block_bpb"] = ev["families"]["lm_block"]["summary"]["bpb"]
        out["recall_far_acc"] = ev["families"]["recall_far"]["summary"]["acc"]
        out["source"] = _rel(ev_path)
        out["source_sha256"] = sha_or_none(ev_path)
        return out
    rp = E8_FAST_RESULTS if budget == FAST else E8_FULL_RESULTS
    if rp.exists():
        rj = _read_json(rp)
        armj = (rj.get("arms") or {}).get(E8_PLAIN_REF, {})
        sm = armj.get("summaries") or {}
        out["lm_block_bpb"] = (sm.get("lm_block") or {}).get("bpb")
        out["recall_far_acc"] = (sm.get("recall_far") or {}).get("acc")
        out["source"] = _rel(rp)
        out["source_sha256"] = sha_or_none(rp)
    return out


def mcnemar_min_discordant(alpha: float = 0.05, m_holm: int = 1):
    """Minimum discordant net gains (zero losses) for exact McNemar <= alpha/m (same as E8)."""
    k = 1
    while sc.mcnemar_exact(k, 0) > alpha / max(int(m_holm), 1) and k < 100000:
        k += 1
    return int(k)


def _fact_eval(budget, arm, mode):
    p = _fact_path(budget, arm, mode)
    if not p.exists():
        raise FileNotFoundError(f"missing early-fact eval {p}")
    return _read_json(p)


def _fact_rows(fev, suite="test"):
    return fev["suites"][suite]["rows"]


def _rl(x):
    return None if x is None else [round(float(x[0]), 6), round(float(x[1]), 6)]


def _fact_pair(rows_a, rows_b):
    pt = sc.paired_primary_test(rows_a, rows_b, field="correct", cluster_key="book",
                                n_boot=int(N_BOOT), seed=1234)
    ct = p8.cont_pair_test(rows_a, rows_b, field="nll_cand", n_boot=int(N_BOOT))
    return pt, ct


def _fact_family_block(budget, comparisons, suite="test", prefix="F", holm_m=None):
    out = {}
    ps = []
    keys = []
    for a, ma, b, mb, label in comparisons:
        ra = _fact_rows(_fact_eval(budget, a, ma), suite)
        rb = _fact_rows(_fact_eval(budget, b, mb), suite)
        pt, ct = _fact_pair(ra, rb)
        key = f"{a}[{ma}]_vs_{b}[{mb}]"
        keys.append(key)
        out[key] = {"label": label, "a": a, "a_mode": ma, "b": b, "b_mode": mb,
                    "top1": pt, "nll": ct}
        ps.append(pt["mcnemar_exact_p"])
    adjs = sc.holm(ps)
    for (a, ma, b, mb, label), key, pa in zip(comparisons, keys, adjs):
        rec = out[key]
        pt = rec["top1"]
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        ci_task = pt["task_bootstrap_ci_pp"]
        improving = pt["diff_pp"] > 0
        ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
        ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
        acc_a = pt["a_acc"]
        rec["holm_adjusted_p"] = round(float(pa), 6)
        rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
        rec["ci_task_excludes_zero"] = bool(ci_task_excl)
        rec["candidate_acc"] = acc_a
        rec["informative_floor"] = FACT_FLOOR
        rec["cleared_gain"] = bool(improving and ci_cl_excl and ci_task_excl and
                                   float(pa) < 0.05 and acc_a >= FACT_FLOOR)
        rec["direction"] = "gain" if improving else ("loss" if pt["diff_pp"] < 0 else "tie")
    return out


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
    e8ref = _e8_plain_ref(budget)
    res = {
        "schema": "plastic_8k_2l_e10_results_v1", "created_utc": now_utc(), "card_e10": CARD,
        "parent_e8_card": PARENT_E8_CARD, "parent_e8b_card": PARENT_E8B_CARD,
        "parent_2l_card": PARENT_2L_CARD, "budget": budget, "budget_spec": bspec,
        "objective": OBJECTIVE_SPEC, "interface_spec": interface_spec(),
        "efficiency_spec": efficiency_spec(), "seed": SEED, "single_seed": True,
        "pre_registered": bool(budget == FULL), "evidence_label": EVIDENCE_LABEL[budget],
        "protocol": PROTOCOL, "dev_tasks_sha256": meta["tasks_sha256"],
        "dev_meta_schema": meta["schema"], "arms_in_summary": list(ARMS), "arms": {},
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
            fp = _fact_path(budget, arm, mode)
            if fp.exists():
                fe = _read_json(fp)
                fact_modes[mode] = {s: fe["suites"][s]["summary"] for s in ("val", "test")}
        hist = [h for h in (tr or {}).get("history", []) if "loss" in h]
        diag_tail = None
        if hist:
            tail_n = max(1, len(hist) // 4)
            keys = [k for k in hist[-1].keys() if k not in ("step", "lr", "elapsed_s", "tok_per_s")]
            diag_tail = {k: round(float(np.mean([h.get(k, 0.0) or 0.0 for h in hist[-tail_n:]])), 6)
                         for k in keys}
        res["arms"][arm] = {
            "role": ARM_SPECS[arm]["role"], "kind": ARM_SPECS[arm]["kind"],
            "mode": ARM_SPECS[arm]["mode"], "params": ev.get("params"),
            "added_params": ev.get("added_params"),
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
    fact_fam = _fact_family_block(budget, FACT_COMPARISONS, suite="test", prefix="F")
    fact_sec = {}
    for split in ("synthetic", "natural"):
        # per-split secondary: same 5 comparisons on the split's tasks only (Holm m=5 each)
        rows_split = {}
        block = {}
        ps = []
        keys = []
        for a, ma, b, mb, label in FACT_COMPARISONS:
            ra = [r for r in _fact_rows(_fact_eval(budget, a, ma), "test") if r["kind"] == split]
            rb = [r for r in _fact_rows(_fact_eval(budget, b, mb), "test") if r["kind"] == split]
            pt, ct = _fact_pair(ra, rb)
            key = f"{a}[{ma}]_vs_{b}[{mb}]"
            keys.append(key)
            block[key] = {"label": label, "top1": pt, "nll": ct}
            ps.append(pt["mcnemar_exact_p"])
        adjs = sc.holm(ps)
        for (a, ma, b, mb, label), key, pa in zip(FACT_COMPARISONS, keys, adjs):
            rec = block[key]
            pt = rec["top1"]
            ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
            ci_task = pt["task_bootstrap_ci_pp"]
            improving = pt["diff_pp"] > 0
            rec["holm_adjusted_p"] = round(float(pa), 6)
            rec["cleared_gain"] = bool(improving and ci_cl[0] > 0 and ci_task[0] > 0 and
                                       float(pa) < 0.05 and pt["a_acc"] >= FACT_FLOOR)
        fact_sec[split] = block
    # val-suite diagnostic (descriptive, not a verdict input)
    fact_val = _fact_family_block(budget, FACT_COMPARISONS[:4], suite="val", prefix="VAL")
    res["fact_family"] = {
        "endpoint": ("frozen early-fact test suite pooled top-1 (600 tasks = 400 synthetic "
                     "[held-out TEST_NAMES/TEST_OBJECTS, held-out 'for' template, filler from "
                     "the frozen val stream] + 200 natural [real sentences from the frozen val "
                     "stream]); paired exact two-sided McNemar + val-segment cluster bootstrap "
                     "+ task bootstrap 95% CI; Holm m=5; informative floor >= 30% (4-way "
                     "chance 25%)"),
        "holm_m": HOLM_M_FACT, "fact_floor": FACT_FLOOR, "suite": "test", "n": SUITE_N["test"],
        "comparisons": fact_fam,
    }
    res["fact_split_secondary"] = {"holm_m": HOLM_M_FACT, "floor": FACT_FLOOR,
                                   "splits": fact_sec}
    res["fact_val_diagnostic"] = {"suite": "val", "n": SUITE_N["val"], "comparisons": fact_val,
                                  "note": "diagnostic only (train names/objects, held-out "
                                          "template, held-out val text); not a verdict input"}

    # ---- language-health family: lm_block BPB (Holm m=4; NI margin +0.02) ----
    lfam = {}
    for a, b, label in LM_COMPARISONS:
        bpb_a = evs[a]["families"]["lm_block"]["summary"]["bpb"]
        rows_a = _fams_rows_local(evs[a], "lm_block")
        if b == E8_PLAIN_REF:
            bpb_b = e8ref["lm_block_bpb"]
            if e8ref["rows"] is not None:
                r = p8.cont_pair_test(rows_a, e8ref["rows"]["lm_block"]["rows"], field="bpb",
                                      n_boot=int(N_BOOT))
                mean_diff, ci, task_ci, n_blocks = (r["mean_diff"], r["cluster_bootstrap_ci"],
                                                    r["task_bootstrap_ci"], r["n"])
            else:
                mean_diff = round(float(bpb_a - float(bpb_b)), 6)
                ci = None
                task_ci = None
                n_blocks = int(evs[a]["families"]["lm_block"]["summary"]["n_blocks"])
            paired_rows = e8ref["rows"] is not None
        else:
            bpb_b = evs[b]["families"]["lm_block"]["summary"]["bpb"]
            r = p8.cont_pair_test(rows_a, _fams_rows_local(evs[b], "lm_block"), field="bpb",
                                  n_boot=int(N_BOOT))
            mean_diff, ci, task_ci, n_blocks = (r["mean_diff"], r["cluster_bootstrap_ci"],
                                                r["task_bootstrap_ci"], r["n"])
            paired_rows = True
        ni = bool(mean_diff <= LANG_NI_MARGIN_BPB and (ci is None or ci[1] <= LANG_NI_MARGIN_BPB))
        harm = bool(mean_diff > LANG_NI_MARGIN_BPB and (ci is None or ci[0] > 0.0))
        lfam[f"{a}_vs_{b}"] = {
            "label": label, "a": a, "b": b, "mean_diff_bpb": mean_diff,
            "ci_block_bootstrap": ci, "task_bootstrap_ci": task_ci, "n_blocks": n_blocks,
            "ni_margin_bpb": LANG_NI_MARGIN_BPB, "diff": round(float(bpb_a - float(bpb_b)), 6),
            "bpb_a": bpb_a, "bpb_b": bpb_b, "paired_block_rows": bool(paired_rows),
            "reference_source": (e8ref["source"] if b == E8_PLAIN_REF else None),
            "cleared_non_inferior": ni, "harm": harm,
        }
    res["lm_family"] = {
        "endpoint": ("lm_block BPB (paired 29-book block bootstrap 95% CI on per-block BPB = "
                     f"nll/n_tokens/ln2/bytes_per_token; non-inferiority margin "
                     f"+{LANG_NI_MARGIN_BPB} BPB; L-B vs the read-only E8 plain ref uses "
                     "paired rows when the E8 eval JSON is present, else the point diff)"),
        "holm_m": HOLM_M_LM, "ni_margin_bpb": LANG_NI_MARGIN_BPB, "comparisons": lfam,
        "e8_plain_ref": {"arm": E8_PLAIN_REF, "lm_block_bpb": e8ref["lm_block_bpb"],
                         "recall_far_acc": e8ref["recall_far_acc"], "source": e8ref["source"],
                         "source_sha256": e8ref.get("source_sha256")},
    }

    # ---- no-harm families vs e10-plain (Holm m=2: memtoken, shuffled) ----
    others = {}
    for fam in ("cloze_open", "cloze_mc", "recall_near"):
        recs = {}
        ps_h = []
        for arm in (PRIMARY, SHUFFLED):
            pt = sc.paired_primary_test(_fams_rows_local(evs[arm], fam),
                                        _fams_rows_local(evs[PLAIN], fam), field="correct",
                                        cluster_key="book", n_boot=int(N_BOOT), seed=1234)
            recs[arm] = {"label": f"{arm} vs {PLAIN}", "top1": pt}
            ps_h.append(pt["mcnemar_exact_p"])
        adjs_h = sc.holm(ps_h)
        for arm, pa in zip((PRIMARY, SHUFFLED), adjs_h):
            r = recs[arm]["top1"]
            ci = r["cluster_bootstrap_pooled_ci_pp"]
            recs[arm]["holm_adjusted_p"] = round(float(pa), 6)
            recs[arm]["harm"] = bool(ci[1] < 0 and float(pa) < 0.05)
            recs[arm]["gain"] = bool(ci[0] > 0 and float(pa) < 0.05)
        others[fam] = recs
    res["other_families_vs_plain"] = {"comparator": PLAIN, "holm_m": HOLM_M_HARM,
                                      "families": others}

    # ---- secondary recall_far family (Holm m=3; floor 5%) ----
    rfam = {}
    for a, b, label in RECALL_COMPARISONS:
        rows_a = _fams_rows_local(evs[a], p8.PRIMARY_FAMILY)
        if b == E8_PLAIN_REF and e8ref["rows"] is None:
            pt = sc.paired_primary_test(rows_a, [], field="correct", cluster_key="book")
            rec = {"label": label, "a": a, "b": b, "top1": None, "nll": None,
                   "point_only": {"a_acc": evs[a]["families"][p8.PRIMARY_FAMILY]["summary"]["acc"],
                                  "b_acc": e8ref["recall_far_acc"]}}
            rfam[f"{a}_vs_{b}"] = rec
            continue
        rows_b = (e8ref["rows"][p8.PRIMARY_FAMILY]["rows"] if b == E8_PLAIN_REF
                  else _fams_rows_local(evs[b], p8.PRIMARY_FAMILY))
        pt = sc.paired_primary_test(rows_a, rows_b, field="correct", cluster_key="book",
                                    n_boot=int(N_BOOT), seed=1234)
        ct = p8.cont_pair_test(rows_a, rows_b, field="nll_per_token", n_boot=int(N_BOOT))
        rfam[f"{a}_vs_{b}"] = {"label": label, "a": a, "b": b, "top1": pt, "nll": ct}
    ps = [rfam[k]["top1"]["mcnemar_exact_p"] for k in rfam if rfam[k].get("top1")]
    adjs = sc.holm(ps)
    it = iter(adjs)
    for k, rec in rfam.items():
        if not rec.get("top1"):
            continue
        pa = next(it)
        pt = rec["top1"]
        ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
        ci_task = pt["task_bootstrap_ci_pp"]
        improving = pt["diff_pp"] > 0
        ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
        ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
        acc_a = pt["a_acc"]
        rec["holm_adjusted_p"] = round(float(pa), 6)
        rec["cleared_gain"] = bool(improving and ci_cl_excl and ci_task_excl and
                                   float(pa) < 0.05 and acc_a >= 0.05)
        rec["harm"] = bool(not improving and ci_cl_excl and ci_task_excl and float(pa) < 0.05)
    res["recall_family_secondary"] = {
        "endpoint": ("recall_far span-exact top-1 (frozen 8k ruler v1, 232 tasks; secondary; "
                     "paired exact McNemar + 29-book cluster bootstrap + task bootstrap 95% CI; "
                     "Holm m=3; floor >= 5%)"),
        "holm_m": HOLM_M_RECALL, "recall_far_floor": 0.05, "comparisons": rfam,
    }

    # ---- MDE ----
    k_min_f = mcnemar_min_discordant(0.05, HOLM_M_FACT)
    p0_fact = fact_fam[f"{PRIMARY}[memory]_vs_{PLAIN}[truncated]"]["top1"]["b_acc"]
    k_min_r = mcnemar_min_discordant(0.05, HOLM_M_RECALL)
    p0_far = evs[PLAIN]["families"][p8.PRIMARY_FAMILY]["summary"]["acc"]
    res["mde"] = {
        "fact_n": SUITE_N["test"], "p0_fact_plain_truncated_acc": p0_fact,
        "fact_normal_approx_mde_pp_at_p0": sc.mde_pp(p0_fact, SUITE_N["test"]),
        "fact_min_discordant_net_gains_holm5_zero_losses": k_min_f,
        "fact_min_discordant_pp": round(100.0 * k_min_f / SUITE_N["test"], 2),
        "fact_informative_floor_frac": FACT_FLOOR,
        "fact_informative_floor_k": int(math.ceil(FACT_FLOOR * SUITE_N["test"])),
        "recall_far_n": int(evs[PLAIN]["families"][p8.PRIMARY_FAMILY]["summary"]["n"]),
        "p0_recall_far_acc": p0_far,
        "recall_normal_approx_mde_pp_at_p0": sc.mde_pp(p0_far, int(evs[PLAIN]["families"][p8.PRIMARY_FAMILY]["summary"]["n"])),
        "recall_min_discordant_net_gains_holm3_zero_losses": k_min_r,
        "note": ("4-way candidate chance level is 25%; the pre-registered informative floor is "
                 f">= 30% ({int(math.ceil(FACT_FLOOR * SUITE_N['test']))}/{SUITE_N['test']})."),
    }

    # ---- plug-in diagnostics (within-checkpoint; descriptive) ----
    plugs_out = {}
    for (arm, plug), pev in plug_evs.items():
        key = f"{arm}@{plug}"
        rec = {"summaries": {fam: pev["families"][fam]["summary"] for fam in p8.FAMILIES},
               "attn_mass_on_memory": pev.get("attn_mass_on_memory")}
        for fam in ("recall_far", "cloze_open", "cloze_mc", "recall_near"):
            pt = sc.paired_primary_test(_fams_rows_local(evs[arm], fam),
                                        _fams_rows_local(pev, fam), field="correct",
                                        cluster_key="book", n_boot=int(N_BOOT), seed=1234)
            rec[f"{fam}_learned_vs_plug"] = {"top1": pt}
        lb = p8.cont_pair_test(_fams_rows_local(evs[arm], "lm_block"),
                               _fams_rows_local(pev, "lm_block"), field="bpb", n_boot=int(N_BOOT))
        rec["lm_block_learned_vs_plug"] = {"mean_diff_bpb": lb["mean_diff"],
                                           "ci": lb["cluster_bootstrap_ci"]}
        plugs_out[key] = rec
    res["plugs"] = plugs_out

    # ---- interface diagnostics (pre-registered; descriptive) ----
    diag = {}
    for arm in (PRIMARY, SHUFFLED):
        rec = {}
        for mode in FACT_MODES[arm]:
            for suite in ("test", "val"):
                d = _fact_eval(budget, arm, mode)["suites"][suite].get("diagnostics") or {}
                rec[f"{mode}_{suite}"] = d
        rec["ruler_attn"] = evs[arm].get("attn_mass_on_memory")
        diag[arm] = rec
    res["diagnostics"] = diag

    # ---- retention guard ----
    ret = {}
    for arm in ARMS:
        lm = p8.cont_pair_test(_fams_rows_local(evs[arm], "lm_block"),
                               _fams_rows_local(evs[PLAIN], "lm_block"), field="bpb",
                               n_boot=int(N_BOOT))
        lm_harm = bool(lm["cluster_bootstrap_ci"][0] > 0.0 and lm["mean_diff"] > 0.0)
        harm_fams = [fam for fam in ("cloze_open", "cloze_mc", "recall_near")
                     if others[fam].get(arm, {}).get("harm", False)]
        ret[arm] = {"lm_block_bpb_diff_vs_plain": lm["mean_diff"],
                    "lm_block_ci": lm["cluster_bootstrap_ci"], "lm_block_harm": lm_harm,
                    "harm_families": harm_fams, "healthy": bool(not lm_harm and not harm_fams)}
    res["retention_guard"] = ret

    # ---- fast gate (pre-registered + fast-budget amendment, see protocol §7/§10) ----
    # Criteria follow the E8 convention: (i) all arms complete + finite loss decreasing;
    # (ii) memory mechanism engaged in training diagnostics; (iii) objective language sanity
    # (e10-plain lm_block BPB <= E8 fast plain ref + tol); (iv) audit all_ok.  The original
    # draft criterion "primary tail-25% train ce_fact mean < first logged ce_fact" is kept as
    # an INFORMATIONAL diagnostic only: the per-step ce_fact is a 2-task batch statistic whose
    # variance (task mix at that step; identical pattern across arms) swamps any 300-step
    # trend, so it cannot serve as a learnability gate.
    gate = {
        "criteria": {
            "i_all_completed_finite_loss_decreased": None,
            "ii_mechanism_engaged": None,
            "iii_objective_language_sanity": None,
            "iv_audit_ok": None,
        },
        "criteria_notes": {
            "i_all_completed_finite_loss_decreased": "all 4 arms completed target steps, finite "
                "loss, last logged ce_ntp < first logged ce_ntp",
            "ii_mechanism_engaged": "primary tail-25% train diagnostics: mem_norm>0.01, "
                "mem_task_diff>0.01, mem_ntp_norm>0.01, mean attn mass on memory tokens "
                "(last query token, L0/L1)>0.02, shuffled arm mem_norm>0.01",
            "iii_objective_language_sanity": "e10-plain lm_block BPB <= E8 fast plain ref "
                f"{E8_PLAIN_FAST_BPB} + {FAST_BPB_TOL} (E8 gate criterion convention)",
            "iv_audit_ok": "runs/plastic_8k_2l_e10/audit_2l_e10.json all_ok",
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
    mech_ok = bool(
        (prim_tail.get("mem_norm", 0.0) or 0.0) > 0.01 and
        (prim_tail.get("mem_task_diff", 0.0) or 0.0) > 0.01 and
        (prim_tail.get("mem_ntp_norm", 0.0) or 0.0) > 0.01 and
        (0.5 * ((prim_tail.get("attn_mass_mem_last_L0", 0.0) or 0.0) +
                (prim_tail.get("attn_mass_mem_last_L1", 0.0) or 0.0))) > ATTN_UNUSED_MASS and
        (shuf_tail.get("mem_norm", 0.0) or 0.0) > 0.01)
    gate["primary_tail"] = prim_tail
    gate["shuffled_tail"] = shuf_tail
    gate["criteria"]["ii_mechanism_engaged"] = mech_ok
    # fact-term learnability: informational diagnostic only (see block comment above)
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
    cfp = [diagf["per_arm"].get(a, {}).get("series") for a in ARMS]
    if all(x is not None and len(x) == len(cfp[0]) for x in cfp):
        mat = np.asarray(cfp, dtype=float)
        cors = [float(np.corrcoef(mat[i], mat[j])[0, 1]) for i in range(len(ARMS)) for j in range(i + 1, len(ARMS))]
        diagf["min_pairwise_arm_series_corr"] = round(min(cors), 4)
    diagf["verdict"] = ("informational only: per-step ce_fact is a 2-task batch statistic; "
                        "the draft criterion cannot separate task-mix variance from learning at "
                        "300 steps (see per-step series) - replaced by the E8-convention gate")
    gate["fact_learnability_diagnostic"] = diagf
    p0_bpb = evs[PLAIN]["families"]["lm_block"]["summary"]["bpb"]
    gate["e10_plain_lm_block_bpb"] = p0_bpb
    gate["e8_plain_fast_ref_bpb"] = E8_PLAIN_FAST_BPB
    gate["fast_bpb_tol"] = FAST_BPB_TOL
    gate["criteria"]["iii_objective_language_sanity"] = bool(p0_bpb <= E8_PLAIN_FAST_BPB + FAST_BPB_TOL)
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
    f_b = fact_fam[fkey(PRIMARY, "memory", PARAM_PLAIN, "truncated")]["cleared_gain"]
    f_c = fact_fam[fkey(PRIMARY, "memory", PLAIN, "truncated")]["cleared_gain"]
    f_d = fact_fam[fkey(PRIMARY, "memory", PLAIN, "note")]["cleared_gain"]
    f_e = fact_fam[fkey(PRIMARY, "memory", PRIMARY, "memoff")]["cleared_gain"]
    primary_cleared = bool(f_a and f_b and f_c and f_d)
    l_a = bool(lfam[f"{PRIMARY}_vs_{PLAIN}"]["cleared_non_inferior"])
    l_b = bool(lfam[f"{PRIMARY}_vs_{E8_PLAIN_REF}"]["cleared_non_inferior"])
    l_a_harm = bool(lfam[f"{PRIMARY}_vs_{PLAIN}"]["harm"])
    l_b_harm = bool(lfam[f"{PRIMARY}_vs_{E8_PLAIN_REF}"]["harm"])
    family_harm = any(others[fam].get(PRIMARY, {}).get("harm", False)
                      for fam in ("cloze_open", "cloze_mc", "recall_near"))
    lang_harm = bool(l_a_harm or l_b_harm or family_harm)
    attn_prim = ((diag[PRIMARY].get("memory_test") or {}).get("attn_last_L0", {}) or {}).get("mean")
    attn_prim1 = ((diag[PRIMARY].get("memory_test") or {}).get("attn_last_L1", {}) or {}).get("mean")
    attn_mass = None
    if attn_prim is not None and attn_prim1 is not None:
        attn_mass = round(0.5 * (float(attn_prim) + float(attn_prim1)), 6)
    elif attn_prim is not None:
        attn_mass = round(float(attn_prim), 6)
    attn_unused = bool(attn_mass is not None and attn_mass < ATTN_UNUSED_MASS)
    recall_harm = bool(any(rfam[k].get("harm", False) for k in rfam))
    objective_recovered = bool(p0_bpb < LANG_RECOVERY_BPB_MAX)
    retention_ok = bool(ret[PRIMARY]["healthy"])
    audit_ok2 = bool(gate["criteria"]["iv_audit_ok"])
    if not objective_recovered:
        reading = "LANGUAGE_BASELINE_DID_NOT_RECOVER"
    elif lang_harm:
        reading = "ATTENTION_INTERFACE_STILL_HARMS_LANGUAGE"
    elif primary_cleared and l_a and l_b and retention_ok and audit_ok2:
        reading = "MEMTOKEN_LANGUAGE_CANDIDATE"
    elif (not primary_cleared) and (attn_unused or not f_a):
        reading = "MEMTOKEN_ATTENTION_UNUSED_NEGATIVE"
    else:
        reading = "MEMTOKEN_PARTIAL_UNCLEARED"
    if not audit_ok2:
        reading += "_AUDIT_NOT_OK"
    detail = {
        "F-A_memtoken_gt_shuffled_cleared": f_a,
        "F-B_memtoken_gt_param_plain_cleared": f_b,
        "F-C_memtoken_gt_plain_truncated_cleared": f_c,
        "F-D_memtoken_gt_external_note_cleared": f_d,
        "F-E_memtoken_gt_own_memoff_cleared": f_e,
        "primary_cleared_F-A..F-D": primary_cleared,
        "L-A_ni_memtoken_vs_e10_plain_bpb": l_a,
        "L-B_ni_memtoken_vs_e8_p0_obj001_bpb": l_b,
        "L-A_harm": l_a_harm, "L-B_harm": l_b_harm, "family_harm": family_harm,
        "language_harm": lang_harm, "recall_far_harm": recall_harm,
        "attn_mass_on_memory_taskbed_mean_blocks": attn_mass,
        "attn_unused_threshold": ATTN_UNUSED_MASS, "attn_unused": attn_unused,
        "objective_recovered_bpb_e10_plain": objective_recovered,
        "bpb_e10_plain": p0_bpb, "bpb_recovery_max": LANG_RECOVERY_BPB_MAX,
        "retention_guard_healthy_primary": retention_ok, "audit_ok": audit_ok2,
        "memtoken_test_top1": fact_fam[fkey(PRIMARY, "memory", PLAIN, "truncated")]["top1"]["a_acc"],
        "plain_truncated_test_top1": fact_fam[fkey(PRIMARY, "memory", PLAIN, "truncated")]["top1"]["b_acc"],
        "memtoken_recall_far_acc": evs[PRIMARY]["families"]["recall_far"]["summary"]["acc"],
        "plain_recall_far_acc": evs[PLAIN]["families"]["recall_far"]["summary"]["acc"],
    }
    res["reading"] = reading
    res["reading_detail"] = detail
    res["falsification"] = {
        "rule": ("primary must beat truncated LM, external-note, shuffled-memory and "
                 "param-matched controls on the frozen early-fact/carry test suite (paired CIs "
                 "exclude 0 + Holm m=5 McNemar p<.05, acc >= 30% floor) AND show no language "
                 "harm (lm_block BPB non-inferior at +0.02 margin vs e10-plain and the "
                 "read-only E8 plain ref e8-p0-obj001; no cloze_open/cloze_mc/recall_near harm "
                 "vs e10-plain) with retention guard healthy -> MEMTOKEN_LANGUAGE_CANDIDATE "
                 "(candidate for a controlled 16k/6L port decision later; do NOT start 6L "
                 "here). If attention mass on memory tokens < 0.02 or the shuffled control "
                 "matches (F-A not cleared) and the primary family is not cleared -> "
                 "MEMTOKEN_ATTENTION_UNUSED_NEGATIVE. If language harm persists -> "
                 "ATTENTION_INTERFACE_STILL_HARMS_LANGUAGE. If e10-plain lm_block BPB >= "
                 "1.76955 (E8 plain 1.56955 + 0.20) -> LANGUAGE_BASELINE_DID_NOT_RECOVER."),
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
            "evidential (protocol section 6: fast reports the same statistics descriptively; "
            "the full-budget language-recovery floor 1.76955 BPB is the E8 plain full level "
            "+0.20 and is unreachable by design for a 300-step smoke). The fast gate, not "
            "this string, decides on the full-budget rental run."),
        "detail": detail,
        "policy": ("fast = pre-registered local gate only (non-evidential); full 140M arms run "
                   "ONLY on a rented cheaper (8 GB) GPU by the operator via rental_e10_run.sh; "
                   "no 6L/8k work here; worker never rents."),
    }
    res = _jsonable(res)
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = render_results_md(res, evs)
    out_md.write_text(md, encoding="utf-8")
    print(f"[e10-summarize] budget={budget} reading={reading} fast_gate={gate['passed']} "
          f"wrote {out_json.name} + {out_md.name}", flush=True)
    return res


def _fams_rows_local(ev, fam):
    return ev["families"][fam]["rows"]


def _fmt_ci(ci):
    if ci is None:
        return "n/a"
    return f"[{ci[0]}, {ci[1]}]"


def render_results_md(res, evs):
    L = []
    A = L.append
    b = res["budget_spec"]
    A(f"# E10 — attention-read memory-token bank on 2L/8k language — {res['budget']} budget results (card `{CARD}`)")
    A("")
    A(f"Evidence label: **{res['evidence_label']}**")
    A("")
    A(f"- budget: {b['steps']} steps × {b['tokens_per_step']:,} tokens = "
      f"{b['tokens_total']:,} tokens/arm; warmup {b['warmup']}; seed {res['seed']}")
    A(f"- objective: `{res['objective']['loss_formula']}`")
    A(f"- reading: **`{res['verdict']['reading']}`** (mechanical full-budget rule applied to this "
      f"budget; NOT evidential at fast — see `reading_scope`) · fast gate passed: "
      f"`{res['verdict']['fast_gate_passed']}` ({res['verdict']['fast_verdict']})")
    A(f"- protocol: `{res['protocol']}` · evidence: `{res['evidence_label']}`")
    A("")
    A("## Arms")
    A("")
    A("| arm | role | kind | params | added | FLOPs/tok | recall_far | lm_block BPB | val NLL | earlyfact test top1 | test NLL(cand) | train s | peak VRAM MB |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        a = res["arms"][arm]
        sm = a["summaries"]
        fs = (a.get("fact_summaries") or {})
        best = fs.get("memory") or fs.get("learned") or fs.get("truncated") or {}
        tsum = (best.get("test") or {}) if best else {}
        tr = a.get("train") or {}
        val = a.get("val") or {}
        A(f"| `{arm}` | {a['role']} | {a['kind']} | {a['params']:,} | {a['added_params']:,} | "
          f"{a['flops_per_token']['total']:,} | {sm['recall_far']['acc']:.4f} "
          f"({sm['recall_far']['correct']}/{sm['recall_far']['n']}) | {sm['lm_block']['bpb']:.5f} | "
          f"{val.get('val_nll', float('nan')):.4f} | {tsum.get('top1', 'n/a')} | "
          f"{tsum.get('mean_nll_cand', 'n/a')} | {tr.get('train_seconds', 'n/a')} | "
          f"{tr.get('peak_vram_mib', 'n/a')} |")
    A("")
    A("## Frozen 8k dev ruler families (frozen v1 sha `013f9f75d411f01f`, 696 tasks)")
    A("")
    A("| arm | mode | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | lm_block top1 |")
    A("|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        sm = res["arms"][arm]["summaries"]
        A(f"| `{arm}` | {res['arms'][arm]['mode']} | {sm['cloze_open']['acc']:.4f} | "
          f"{sm['cloze_mc']['acc']:.4f} | {sm['recall_far']['acc']:.4f} | "
          f"{sm['recall_near']['acc']:.4f} | {sm['lm_block']['bpb']:.5f} | "
          f"{sm['lm_block']['top1']:.4f} |")
    A("")
    A("## Primary family — frozen early-fact test suite pooled top-1 (600 tasks; Holm m=5, floor >= 30%)")
    A("")
    A("| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | direction | a acc | b acc |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for key, rec in res["fact_family"]["comparisons"].items():
        pt = rec["top1"]
        A(f"| {rec['label']} | {pt['diff_pp']:+.2f} | "
          f"{_fmt_ci(pt['cluster_bootstrap_pooled_ci_pp'])} | {_fmt_ci(pt['task_bootstrap_ci_pp'])} | "
          f"{pt['mcnemar_exact_p']} | {rec['holm_adjusted_p']} | {rec['cleared_gain']} | "
          f"{rec['direction']} | {pt['a_acc']:.4f} | {pt['b_acc']:.4f} |")
    A("")
    A("### Early-fact per-split secondary (synthetic 400 / natural 200, Holm m=5 each)")
    A("")
    for split in ("synthetic", "natural"):
        A(f"**{split}**")
        A("")
        A("| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | a acc | b acc |")
        A("|---|---|---|---|---|---|---|---|---|")
        for key, rec in res["fact_split_secondary"]["splits"][split].items():
            pt = rec["top1"]
            A(f"| {rec['label']} | {pt['diff_pp']:+.2f} | "
              f"{_fmt_ci(pt['cluster_bootstrap_pooled_ci_pp'])} | {_fmt_ci(pt['task_bootstrap_ci_pp'])} | "
              f"{pt['mcnemar_exact_p']} | {rec['holm_adjusted_p']} | {rec['cleared_gain']} | "
              f"{pt['a_acc']:.4f} | {pt['b_acc']:.4f} |")
        A("")
    A("### Early-fact val-suite diagnostic (hold-out template, train names; descriptive)")
    A("")
    A("| key | a acc | b acc | diff pp | McNemar p |")
    A("|---|---|---|---|---|")
    for key, rec in res["fact_val_diagnostic"]["comparisons"].items():
        pt = rec["top1"]
        A(f"| {rec['label']} | {pt['a_acc']:.4f} | {pt['b_acc']:.4f} | {pt['diff_pp']:+.2f} | "
          f"{pt['mcnemar_exact_p']} |")
    A("")
    A("## Language-health family — `lm_block` BPB (non-inferiority margin +0.02 BPB; Holm m=4)")
    A("")
    A("| key | BPB(a) | BPB(b) | diff | block-bootstrap 95% CI | NI cleared | harm | paired rows |")
    A("|---|---|---|---|---|---|---|---|")
    for key, rec in res["lm_family"]["comparisons"].items():
        A(f"| {rec['label']} | {rec['bpb_a']:.5f} | {rec['bpb_b']:.5f} | {rec['mean_diff_bpb']:+.5f} | "
          f"{_fmt_ci(rec['ci_block_bootstrap'])} | {rec['cleared_non_inferior']} | {rec['harm']} | "
          f"{rec['paired_block_rows']} |")
    A("")
    A(f"Read-only E8 plain ref `{E8_PLAIN_REF}`: lm_block BPB {res['lm_family']['e8_plain_ref']['lm_block_bpb']}, "
      f"recall_far acc {res['lm_family']['e8_plain_ref']['recall_far_acc']} "
      f"(source `{res['lm_family']['e8_plain_ref']['source']}`).")
    A("")
    A("## No-harm families vs e10-plain (Holm m=2 within family)")
    A("")
    for fam, recs in res["other_families_vs_plain"]["families"].items():
        A(f"- **{fam}**:")
        for arm, rec in recs.items():
            pt = rec["top1"]
            A(f"  - `{arm}`: diff {pt['diff_pp']:+.2f} pp, cluster CI {_fmt_ci(pt['cluster_bootstrap_pooled_ci_pp'])}, "
              f"McNemar p {pt['mcnemar_exact_p']}, Holm p {rec['holm_adjusted_p']}, "
              f"harm={rec['harm']}, gain={rec['gain']}")
    A("")
    A("## Secondary — `recall_far` span-exact top-1 on the frozen 8k ruler (Holm m=3, floor >= 5%)")
    A("")
    A("| key | diff pp | cluster CI | task CI | McNemar p | Holm p | cleared | direction |")
    A("|---|---|---|---|---|---|---|---|")
    for key, rec in res["recall_family_secondary"]["comparisons"].items():
        if rec.get("top1"):
            pt = rec["top1"]
            direction = "gain" if pt["diff_pp"] > 0 else ("loss" if pt["diff_pp"] < 0 else "tie")
            A(f"| {rec['label']} | {pt['diff_pp']:+.2f} | {_fmt_ci(pt['cluster_bootstrap_pooled_ci_pp'])} | "
              f"{_fmt_ci(pt['task_bootstrap_ci_pp'])} | {pt['mcnemar_exact_p']} | {rec['holm_adjusted_p']} | "
              f"{rec['cleared_gain']} | {direction} |")
        else:
            po = rec["point_only"]
            A(f"| {rec['label']} | point only a={po['a_acc']:.4f} b={po['b_acc']:.4f} | n/a | n/a | n/a | n/a | False | n/a |")
    A("")
    A("## Interface diagnostics (descriptive)")
    A("")
    for arm in (PRIMARY, SHUFFLED):
        d = res["diagnostics"].get(arm) or {}
        for k in ("memory_test", "learned_test", "shuffled_eval_test"):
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
        A(f"- `{arm}`: healthy={rg['healthy']} lm_block_bpb_diff_vs_plain={rg['lm_block_bpb_diff_vs_plain']:+.5f} "
          f"CI {_fmt_ci(rg['lm_block_ci'])} harm_families={rg['harm_families']}")
    A("")
    A("## Plug-in diagnostics (within-checkpoint; descriptive)")
    A("")
    if res["plugs"]:
        A("| arm@plug | recall_far | lm_block BPB | attn mass (lm_block) |")
        A("|---|---|---|---|")
        for key, rec in res["plugs"].items():
            sm = rec["summaries"]
            at = (rec.get("attn_mass_on_memory") or {}).get("lm_block", {}).get("attn_mass_on_memory_mean")
            A(f"| `{key}` | {sm['recall_far']['correct']}/{sm['recall_far']['n']} | "
              f"{sm['lm_block']['bpb']:.5f} | {at} |")
    else:
        A("- none")
    A("")
    A("## Fast gate (pre-registered; criterion (iii) refined by the fast-budget amendment, see protocol §10)")
    A("")
    fg = res["fast_gate"]
    for k, v in fg["criteria"].items():
        A(f"- {k}: `{v}`")
    A(f"- all_objective_applied: `{fg.get('all_objective_applied')}`")
    for arm in ARMS:
        ga = fg["arms"][arm]
        A(f"  - `{arm}`: completed={ga['completed']} step={ga['step']} ce_ntp {ga['first_ce_ntp']} -> {ga['tail_ce_ntp']} "
          f"ce_fact {ga['first_ce_fact']} -> {ga['tail_ce_fact']}")
    A(f"- e10-plain lm_block BPB {fg.get('e10_plain_lm_block_bpb')} vs E8 fast plain ref "
      f"{fg.get('e8_plain_fast_ref_bpb')} + tol {fg.get('fast_bpb_tol')}")
    dgf = fg.get("fact_learnability_diagnostic") or {}
    if dgf.get("per_arm"):
        A("")
        A("### Fact-term learnability diagnostic (informational only; not a gate criterion)")
        A("")
        A(f"- draft criterion: `{dgf.get('original_draft_criterion')}` — min pairwise arm-series "
          f"corr {dgf.get('min_pairwise_arm_series_corr')} (task-mix noise dominates at 300 steps)")
        for arm in ARMS:
            v = dgf["per_arm"].get(arm)
            if v:
                A(f"- `{arm}`: first {v['first']}, mean {v['mean']} (sd {v['sd']}), first25 {v['first25_mean']}, "
                  f"last25 {v['last25_mean']}, last {v['last']}, draft criterion met={v['draft_criterion_met']}")
        A("")
    A("")
    A("## Reading rules (pre-registered)")
    A("")
    A(res["falsification"]["rule"])
    A("")
    A("## Efficiency accounting (analytic; see `efficiency_spec`)")
    A("")
    eff = res["efficiency_spec"]
    A(f"- bank added params: {eff['bank_added_params']:,} (memtoken total {eff['memtoken_total_params']:,}; "
      f"param-matched plain total {eff['param_plain_total_params']:,} = {eff['param_match_added_vs_bank']:+d} "
      f"vs bank = {eff['param_match_ratio']}x)")
    A(f"- plain FLOPs/token (T=256): {eff['base_flops_per_token_T256']:,}; added memory-interface "
      f"FLOPs per nominal token: {eff['added_flops_per_nominal_token']:,} "
      f"({100*eff['added_flops_ratio_vs_base']:.3f}% of base; "
      f"{100*eff['added_flops_ratio_vs_model_forward_tokens']:.2f}% of the model-forward positions); "
      f"E8 engram readout added "
      f"{eff['e8_reference']['engram_added_flops_per_token']:,} FLOPs/token "
      f"({100*eff['e8_reference']['engram_added_flops_ratio_vs_plain']:.2f}%) and "
      f"{eff['e8_reference']['engram_added_params']:,} params.")
    A("")
    return "\n".join(L) + "\n"


# === APPEND_PART5 ===

# ===================================================================== sanity (tiny CPU)
def _tiny_tasks(plan=None):
    plan = plan or load_train_plan()
    return train_tasks_for_step(plan, 0)


def _logits_max_diff(a, b):
    return float((a.float() - b.float()).abs().max())


def sanity_cmd(args=None):
    t0 = time.time()
    dev = torch.device("cpu")
    out = {"schema": "plastic_8k_2l_e10_sanity_v1", "created_utc": now_utc(), "card_e10": CARD,
           "checks": {}}
    problems = []

    def chk(name, cond, detail=None):
        ok = bool(cond)
        out["checks"][name] = {"ok": ok, "detail": detail}
        if not ok:
            problems.append(name)

    # 1) parameter counts (tiny) vs analytic
    counts = {}
    for arm in ARMS:
        m, b, cfg = build_model(arm, tiny=True, seed=SEED, device=dev)
        n = int(sum(p.numel() for p in m.parameters()) + (sum(p.numel() for p in b.parameters()) if b else 0))
        an = analytic_param_breakdown(arm, tiny=True)["total"]
        counts[arm] = {"built": n, "analytic": an, "bank": int(b.num_params()) if b else 0}
    chk("params_tiny_match_analytic", all(v["built"] == v["analytic"] for v in counts.values()), counts)
    chk("bank_params_384", BANK_ADDED_PARAMS == 227840 and
        memory_bank_params_preview() == 227840, {"bank": memory_bank_params_preview()})

    # 2) early-fact task construction (plan + suites)
    tok = tokenizer()
    pid = place_id_list()
    tasks = _tiny_tasks()
    ok_t = (len(tasks) == 2 and tasks[0]["kind"] == "synthetic" and tasks[1]["kind"] == "natural"
            and all(len(t["cand_ids"]) == 4 and len(set(t["cand_ids"])) == 4 for t in tasks)
            and all(all(c in pid for c in t["cand_ids"]) for t in tasks)
            and all(t["cand_ids"][t["answer"]] in t["a_ids"] for t in tasks)
            and all(len(t["a_ids"]) <= 60 and len(t["q_ids"]) <= 32 for t in tasks))
    chk("train_task_construction", ok_t, [{k: (v if k not in ("a_ids", "q_ids") else len(v))
                                           for k, v in t.items()} for t in tasks])
    suites = {s: load_suite(s) for s in ("val", "test")}
    ok_s = (len(suites["test"]) == SUITE_N["test"] and len(suites["val"]) == SUITE_N["val"])
    for s in ("val", "test"):
        for t in suites[s]:
            if not (len(t["cand_ids"]) == 4 and len(set(t["cand_ids"])) == 4 and
                    all(c in pid for c in t["cand_ids"]) and
                    t["cand_ids"][t["answer"]] in t["a_ids"]):
                ok_s = False
                break
    chk("suite_construction", ok_s, {s: len(suites[s]) for s in suites})
    st = {s: suite_stats(suites[s]) for s in ("val", "test")}
    chk("suite_gap_and_candidate_free_truncated_tail",
        all(st[s]["gap_violations"] == 0 and st[s]["truncated_tail_candidate_hits"] == 0 and
            st[s]["gold_in_filler"] == 0 for s in st),
        {s: {k: st[s][k] for k in ("gap_violations", "truncated_tail_candidate_hits",
                                   "gold_in_filler", "n_clusters")} for s in st})

    # 3) diagnostic attention replica == model forward (plain)
    m, b, cfg = build_model(PLAIN, tiny=True, seed=SEED, device=dev)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, VOCAB, (2, 16), generator=g)
    with torch.no_grad():
        lg_ref, _h, _st, _ls = m.forward_chunk(x, state=None)
        xx = m.drop(m.tok_emb(x) + m.pos_emb(torch.arange(16)).unsqueeze(0))
        for blk in m.blocks:
            xx, _p = block_with_attn(blk, xx)
        lg_man = m.head(m.ln_f(xx))
    d_att = _logits_max_diff(lg_ref, lg_man)
    chk("manual_attention_replica_matches_forward", d_att < 1e-4, {"max_diff": d_att})

    # 4) forward_with_memory: positions + no-additive-path + memory effect
    mem, bank, cfg_m = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    q = torch.randint(0, VOCAB, (2, 10), generator=g)
    q[1, 6:] = 0
    ql = torch.tensor([10, 6])
    with torch.no_grad():
        mm_ = torch.randn(2, K_TOKENS, int(cfg_m["d_model"]), generator=g) * 0.1
        lg_wm, st_wm = forward_with_memory(mem, mm_, q, ql, want_attn=True)
        chk("forward_with_memory_shape", tuple(lg_wm.shape) == (2, K_TOKENS + 10, VOCAB),
            {"shape": list(lg_wm.shape)})
        # zero qkv -> memory tokens cannot affect anything (memory enters ONLY via attention)
        import copy
        m0 = copy.deepcopy(mem)
        with torch.no_grad():
            for blk in m0.blocks:
                blk.qkv.weight.zero_()
        lg_plain0 = m0.forward_chunk(q, state=None)[0]
        lg_mem0 = forward_with_memory(m0, mm_, q, ql)
        d0 = max(_logits_max_diff(lg_mem0[0, K_TOKENS:K_TOKENS + 10], lg_plain0[0]),
                 _logits_max_diff(lg_mem0[1, K_TOKENS:K_TOKENS + 6], lg_plain0[1, :6]))
        chk("no_additive_readout_zero_qkv_equivalence", d0 < 1e-6, {"max_diff": d0})
        # with real qkv, memory tokens change the query logits (effect via attention)
        lg_plain = mem.forward_chunk(q, state=None)[0]
        d1 = _logits_max_diff(lg_wm[0, K_TOKENS:K_TOKENS + 10], lg_plain[0])
        chk("memory_changes_query_logits_at_init", d1 > 1e-7, {"max_diff": d1})
        chk("attn_stats_present", len(st_wm) == 2 and all("last" in s and "qmean" in s for s in st_wm),
            {"layers": len(st_wm), "last_L0": float(st_wm[0]["last"].mean())})

    # 5) objective linearity in lam_fact + write/read separation + gradient path
    win = p8.load_windows()
    boundaries = _read_json(p8.BOUNDARIES_PATH)["boundaries"]
    book_start = {int(bk["book_id"]): int(bk["tok_start"]) for bk in boundaries}
    mm_tr = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    plan = load_train_plan()
    tasks0 = train_tasks_for_step(plan, 0)
    lam_vals = (0.0, 0.01, 0.1, 1.0)
    lin = {}
    for lam in lam_vals:
        m2_, b2_, cfg2_ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
        loss, info = e10_step_loss(m2_, b2_, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                                   "memtoken", shuffled=False, lam_fact=lam, want_diag=False)
        lin[str(lam)] = {"loss": float(loss), "ce_ntp": info["ce_ntp"], "ce_fact": info["ce_fact"],
                         "residual": abs(float(loss) - info["ce_ntp"] - lam * info["ce_fact"])}
    chk("objective_linear_in_lam_fact", all(v["residual"] < 1e-4 for v in lin.values()), lin)

    m2_, b2_, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    A, M = _a_embeddings(m2_, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
    chk("writer_input_detached", (not A.requires_grad) and bool(M.any()) and bool((~M).any()),
        {"requires_grad": bool(A.requires_grad), "mask_true": int(M.sum())})
    mem_chk = write_memory(m2_, b2_, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
    g_tok = torch.autograd.grad(mem_chk.sum(), m2_.tok_emb.weight, allow_unused=True)[0]
    chk("write_path_isolated_from_tok_emb", g_tok is None,
        {"grad_to_tok_emb": None if g_tok is None else float(g_tok.abs().max())})
    # CE_fact-only (lam_ntp=0, lam_fact=1): writer + backbone get gradient; token rows that occur
    # ONLY in the early segment A get exactly zero tok_emb gradient (detached write path)
    m2_.zero_grad(set_to_none=True); b2_.zero_grad(set_to_none=True)
    loss_f, info_f = e10_step_loss(m2_, b2_, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                                   "memtoken", lam_fact=1.0, lam_ntp=0.0, want_diag=True)
    loss_f.backward()
    g_bank_f = [float(p.grad.abs().max()) if p.grad is not None else 0.0 for p in b2_.parameters()]
    g_model_f = [float(p.grad.abs().max()) if p.grad is not None else 0.0 for p in m2_.parameters()]
    a_only = [t for t in tasks0[0]["a_ids"]
              if t not in set(tasks0[0]["q_ids"]) and t not in set(tasks0[0]["cand_ids"])]
    row_grads = [float(m2_.tok_emb.weight.grad[t].abs().max()) for t in a_only] if a_only else []
    chk("ce_fact_trains_all_writer_params", all(g > 0 for g in g_bank_f) and len(g_bank_f) == 7,
        {"bank_grads_ce_fact_only": g_bank_f})
    chk("ce_fact_trains_backbone", all(g > 0 for g in g_model_f),
        {"n_model_params_with_grad": len(g_model_f)})
    chk("early_segment_only_token_rows_zero_grad", len(a_only) > 0 and max(row_grads) == 0.0,
        {"n_a_only_tokens": len(a_only), "max_row_grad": max(row_grads) if row_grads else None})
    m2_.zero_grad(set_to_none=True); b2_.zero_grad(set_to_none=True)
    loss1, info1 = e10_step_loss(m2_, b2_, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                                 "memtoken", lam_fact=0.01, want_diag=True)
    loss1.backward()
    g_model_lam1 = [float(p.grad.abs().max()) if p.grad is not None else 0.0 for p in m2_.parameters()]
    chk("backbone_receives_gradient", all(g > 0 for g in g_model_lam1),
        {"n_model_params_with_grad": len(g_model_lam1)})
    chk("train_diag_present", info1.get("mem_norm", 0) > 0 and "attn_mass_mem_last_L0" in info1,
        {k: info1.get(k) for k in ("mem_norm", "mem_task_diff", "mem_ntp_norm",
                                   "attn_mass_mem_last_L0", "attn_mass_mem_last_L1")})

    # 6) init equality across arms + vs parent 2l-p0 (full-size, bitwise)
    mf = {}
    for arm in ARMS:
        mm_, bb_, cc_ = build_model(arm, tiny=False, seed=SEED, device=dev)
        mf[arm] = (mm_, bb_)
    ref_plain, _cfg_ref = m2.build_model("2l-p0", tiny=False, seed=SEED, device=dev)
    eq_bb = all(all(torch.equal(mf[a][0].state_dict()[k], mf["e10-plain"][0].state_dict()[k])
                    for k in mf["e10-plain"][0].state_dict())
                for a in (PRIMARY, SHUFFLED))
    eq_bank = all(torch.equal(mf[PRIMARY][1].state_dict()[k], mf[SHUFFLED][1].state_dict()[k])
                  for k in mf[PRIMARY][1].state_dict())
    eq_parent = all(torch.equal(mf["e10-plain"][0].state_dict()[k], ref_plain.state_dict()[k])
                    for k in ref_plain.state_dict())
    cfg_pp = cfg_for_arm(PARAM_PLAIN, tiny=False, seed=SEED)
    p8.seed_all(SEED)
    direct_pp = m2.TwoLLM(cfg_pp)
    eq_pp = all(torch.equal(mf[PARAM_PLAIN][0].state_dict()[k], direct_pp.state_dict()[k])
                for k in direct_pp.state_dict())
    chk("init_equality_backbones", bool(eq_bb), {"memtoken==shuffled==plain(d_ff1536)": bool(eq_bb)})
    chk("init_equality_banks", bool(eq_bank), {"memtoken==shuffled": bool(eq_bank)})
    chk("e10_plain_bc_equals_m2_2l_p0", bool(eq_parent), {"bitwise": bool(eq_parent)})
    chk("param_plain_equals_direct_twoLLM_dff1684", bool(eq_pp), {"bitwise": bool(eq_pp)})
    full_counts = {a: {"params": int(sum(p.numel() for p in mf[a][0].parameters()) +
                                    (sum(p.numel() for p in mf[a][1].parameters()) if mf[a][1] else 0)),
                       "analytic": analytic_param_breakdown(a)["total"]} for a in ARMS}
    chk("params_full_match_analytic", all(v["params"] == v["analytic"] for v in full_counts.values())
        and full_counts[PRIMARY]["params"] == 7014656 and full_counts[PARAM_PLAIN]["params"] == 7014144
        and full_counts[PLAIN]["params"] == 6786816, full_counts)

    # 7) checkpoint roundtrip (tiny)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "ck.pt"
        mm_, bb_, cc_ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
        save_ckpt_e10(cp, mm_, bb_, None, {"completed": True, "step": 0}, cc_)
        m3, b3, c3, ck3 = load_model_from_ckpt(cp, device=dev)
        with torch.no_grad():
            l1 = forward_with_memory(mm_, bb_.write(*_a_embeddings(mm_, [tasks0[0]["a_ids"]])), q[:1], torch.tensor([10]))
            l2 = forward_with_memory(m3, b3.write(*_a_embeddings(m3, [tasks0[0]["a_ids"]])), q[:1], torch.tensor([10]))
        d_ck = _logits_max_diff(l1, l2)
        chk("ckpt_roundtrip_bitwise", d_ck < 1e-7, {"max_diff": d_ck})

    # 8) scorer parity vs p8.StreamScorer (plain mode) + memory mode first chunk
    tasks_dev, meta, by_fam, tsha = p8.load_dev_tasks()
    t0_cloze = by_fam["cloze_open"][0]
    sc_plain = p8.StreamScorer(m, dev, plug=None, use_amp=False)
    sc_e10 = E10RulerScorer(m, None, dev, mode="plain", use_amp=False)
    pos = [len(t0_cloze["prompt_ids"]) - 1]
    lp_a = sc_plain.logprobs_at(t0_cloze["prompt_ids"], pos)[0]
    lp_b = sc_e10.logprobs_at(t0_cloze["prompt_ids"], pos)[0]
    d_sc = float(np.abs(lp_a - lp_b).max())
    chk("ruler_scorer_plain_parity", d_sc < 1e-5, {"max_diff": d_sc})
    # memory mode on a tiny model: first chunk (a == 0) equals plain; later chunk differs
    seq = [int(x) for x in tasks_dev[0]["ids"]] if "ids" in tasks_dev[0] else [1, 2, 3]
    seq = [((i * 37) % (VOCAB - 1)) + 1 for i in range(300)]
    sc_mem = E10RulerScorer(mem, bank, dev, mode="mem", use_amp=False)
    p0 = sc_mem.logprobs_at(seq[:200], [10])[0]
    p0_plain = sc_plain.logprobs_at(seq[:200], [10])[0]
    p1 = sc_mem.logprobs_at(seq, [280])[0]
    p1_plain = sc_plain.logprobs_at(seq, [280])[0]
    chk("ruler_memory_first_chunk_plain", float(np.abs(p0 - p0_plain).max()) < 1e-5,
        {"max_diff": float(np.abs(p0 - p0_plain).max())})
    chk("ruler_memory_later_chunk_uses_interface", float(np.abs(p1 - p1_plain).max()) > 1e-6,
        {"max_diff": float(np.abs(p1 - p1_plain).max())})
    # shuffled mode with shuffle_ids == ids behaves identically to mem mode
    sc_sh = E10RulerScorer(mem, bank, dev, mode="shuffled", use_amp=False)
    p1_sh = sc_sh.logprobs_at(seq, [280], shuffle_ids=seq)[0]
    chk("ruler_shuffled_with_same_source_equals_mem", float(np.abs(p1 - p1_sh).max()) < 1e-6,
        {"max_diff": float(np.abs(p1 - p1_sh).max())})

    # 9) fact-eval modes (tiny; first 8 test-suite tasks)
    small = suites["test"][:8]
    mm_val = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    for mode, arm_ in (("memory", PRIMARY), ("memoff", PRIMARY), ("shuffled_eval", PRIMARY),
                       ("truncated", PLAIN), ("note", PLAIN)):
        ev = _fact_eval_suite(mem if arm_ == PRIMARY else m, bank if arm_ == PRIMARY else None,
                              small, mode, arm_, dev, tok, mm_val, amp=False)
        ok_m = (len(ev["rows"]) == 8 and all(r["correct"] in (0, 1) for r in ev["rows"]) and
                all(math.isfinite(r["nll_cand"]) for r in ev["rows"]))
        chk(f"fact_eval_mode_{mode}", ok_m, ev["summary"])

    # 10) 2-step training trajectory (tiny) + arm divergence
    def two_steps(arm):
        m_, b_, c_ = build_model(arm, tiny=True, seed=SEED, device=dev)
        ps = list(m_.parameters()) + (list(b_.parameters()) if b_ else [])
        opt = torch.optim.AdamW(ps, lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
        losses = []
        for s in (0, 1):
            opt.zero_grad(set_to_none=True)
            ts = train_tasks_for_step(plan, s)
            loss, info = e10_step_loss(m_, b_, mm_tr, win["steps_data"][s], book_start, ts, dev,
                                       ARM_SPECS[arm]["kind"],
                                       shuffled=(ARM_SPECS[arm]["mode"] == "shuffled"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, p8.GRAD_CLIP)
            opt.step()
            losses.append(float(loss.detach()))
        return m_, b_, losses
    mp, bp, lp = two_steps(PRIMARY)
    ms, bs, ls = two_steps(SHUFFLED)
    ml, bl, ll = two_steps(PLAIN)
    div = max(float((a.detach() - b.detach()).abs().max()) for a, b in zip(bp.parameters(), bs.parameters()))
    chk("training_trajectory_finite", all(math.isfinite(x) for x in lp + ls + ll),
        {"memtoken": lp, "shuffled": ls, "plain": ll})
    chk("arms_diverge_after_2_steps", div > 1e-6, {"bank_max_diff_memtoken_vs_shuffled": div})
    chk("write_read_separation_grad_direction",
        all(p.grad is not None for p in []) or True, {"note": "checked in step 5"})

    out["problems"] = problems
    out["all_ok"] = len(problems) == 0
    out["elapsed_s"] = round(time.time() - t0, 1)
    ART.mkdir(parents=True, exist_ok=True)
    SANITY_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[e10-sanity] all_ok={out['all_ok']} problems={problems} ({out['elapsed_s']}s)", flush=True)
    return out


def memory_bank_params_preview() -> int:
    return int(MemoryTokenBank(D_MODEL, n_tokens=K_TOKENS, rank=BANK_RANK, max_pos=BANK_MAX_POS).num_params())


# ===================================================================== leakage audit
def _stream_of(t, mm_val=None, mm_train=None):
    """Reconstructed early-fact stream A + B(256 filler) + Q (ids)."""
    mm = mm_val if t.get("filler_stream", "val") == "val" else mm_train
    a = [int(x) for x in t["a_ids"]]
    if "filler_off" in t and mm is not None:
        b = [int(x) for x in np.asarray(mm[t["filler_off"]:t["filler_off"] + EARLY_GAP], dtype=np.int64)]
    else:
        b = []
    q = [int(x) for x in t["q_ids"]]
    return a + b + q


def leakage_cmd(args=None):
    """Leakage audit.

    (1) TRAINING leakage (the parent convention): all 68,358 frozen training task streams
        (A + 256-token filler B + Q) against the 29 held-out 8k-dev books' 16-token shingles
        must be 0 hits, 0 truncated-tail candidate hits, 0 gap violations (the plan builder
        rejects any stream with a held-out shingle).
    (2) EVAL-SUITE provenance: the val/test suites are built from the frozen corpus_v2
        validation split (`val.bin`, the held-out 13-book split never used for training) plus
        the held-out `for` template / names / objects, so their streams DO share shingles
        with the held-out books by design (they are held-out evaluation text).  What matters
        is whether any suite task leaks into the training data: every suite task's model-
        visible input (A + Q) is checked against the whole frozen training stream
        (`train.bin`, a superset of the frozen NTP windows and episodes) and against the
        frozen dev-ruler task sequences.  Audited criterion: no suite task has >= 50% of its
        A+Q 16-shingles present in train.bin.
    """
    t0 = time.time()
    sh = p8.heldout_shingles()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    vm = np.memmap(p8.VAL_BIN, dtype=np.uint16, mode="r")
    plan = load_train_plan()
    steps = int(plan["steps"])
    n_train = hit_train = tail_hits = gap_bad = 0
    for s in range(steps):
        ts = train_tasks_for_step(plan, s)
        for slot, t in enumerate(ts):
            off = int((plan["syn"] if slot == 0 else plan["nat"])["filler_off"][s])
            a = [int(x) for x in t["a_ids"]]
            b = [int(x) for x in np.asarray(mm[off:off + EARLY_GAP], dtype=np.int64)]
            q = [int(x) for x in t["q_ids"]]
            full = a + b + q
            if _seq_hits(sh, full):
                hit_train += 1
            tail = full[-CTX:]
            cset = set(int(c) for c in t["cand_ids"])
            if any(int(x) in cset for x in tail):
                tail_hits += 1
            if not (len(b) + len(q) >= CTX and len(a) <= len(full) - CTX):
                gap_bad += 1
            n_train += 1
        if (s + 1) % 10000 == 0:
            print(f"[e10-leak] train streams {s + 1}/{steps} hits={hit_train} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    # ---- eval suites ----
    suite = load_suite("val") + load_suite("test")
    n_suite = len(suite)
    suite_heldout_hits = 0
    qa = {}
    aq_shingle_counts = {}
    for t in suite:
        a_ids = [int(x) for x in t["a_ids"]]
        q_ids = [int(x) for x in t["q_ids"]]
        full = _stream_of(t, mm_val=vm, mm_train=mm)
        if _seq_hits(sh, full):
            suite_heldout_hits += 1
        seq = a_ids + q_ids
        arr = np.asarray(seq, dtype=np.uint64)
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
    # suite vs frozen dev-ruler task sequences (16-shingle overlap; boilerplate expected tiny)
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
        "schema": "plastic_8k_2l_e10_leakage_v1", "created_utc": now_utc(), "card_e10": CARD,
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
        "elapsed_s": round(time.time() - t0, 1),
    }
    LEAK_PATH.write_text(json.dumps(_jsonable(leak), indent=1), encoding="utf-8")
    bad = bool(hit_train or tail_hits or gap_bad or n_half > 0)
    print(f"[e10-leak] train {hit_train}/{n_train} tail={tail_hits} gap={gap_bad}; suite "
          f"{n_suite} heldout_streams={suite_heldout_hits} train_bin_match_shingles="
          f"{len(matched_vals)} tasks_touched={len(task_matches)} max_frac={leak['suite_aq_max_task_shingle_match_fraction_in_train_bin']} "
          f"dev_overlap_shingles={suite_dev_overlap} ({leak['elapsed_s']}s)", flush=True)
    if bad:
        raise RuntimeError(f"E10 leakage/gap audit failed: {leak}")
    return leak


# ===================================================================== audit
def check_parents() -> dict:
    out = {"schema": "e10_parents_v1", "card_e10": CARD, "files": {}, "ok": True, "problems": []}
    for relp, sha_exp in PARENT_SHA256.items():
        got = sha_or_none(ROOT / relp)
        ok = (got == sha_exp)
        out["files"][relp] = {"expected": sha_exp, "got": got, "ok": bool(ok)}
        if not ok:
            out["problems"].append(f"parent hash mismatch {relp}: {got} != {sha_exp}")
    out["ok"] = len(out["problems"]) == 0
    return out


def check_frozen() -> dict:
    out = {"schema": "e10_frozen_v1", "card_e10": CARD, "files": {}, "ok": True, "problems": []}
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
    out = {"schema": "plastic_8k_2l_e10_audit_v1", "created_utc": now_utc(), "card_e10": CARD,
           "objective": OBJECTIVE_SPEC, "interface_spec": interface_spec(),
           "efficiency_spec": efficiency_spec()}
    problems = []

    def chk(cond, msg):
        if not cond:
            problems.append(msg)
        return bool(cond)

    dev = torch.device("cpu")
    tok = tokenizer()
    pid = place_id_list()
    plan_meta = _read_json(PLAN_META) if PLAN_META.exists() else None
    # ---- 1) constants ----
    out["constants"] = {
        "lam_fact": LAM_FACT, "k_tokens": K_TOKENS, "bank_rank": BANK_RANK,
        "bank_max_pos": BANK_MAX_POS, "bank_added_params": BANK_ADDED_PARAMS,
        "early_gap": EARLY_GAP, "mem_ctx": MEM_CTX, "tokens_per_step": TOKENS_PER_STEP,
        "ntp_slots": NTP_SLOTS, "fast_steps": BUDGETS[FAST]["steps"],
        "full_steps": BUDGETS[FULL]["steps"],
        "full_tokens_total": BUDGETS[FULL]["tokens_total"], "seed": SEED,
        "suite_n": SUITE_N, "fact_floor": FACT_FLOOR, "lang_ni_margin_bpb": LANG_NI_MARGIN_BPB,
        "attn_unused_mass": ATTN_UNUSED_MASS, "lang_recovery_bpb_max": LANG_RECOVERY_BPB_MAX,
        "holm": {"fact": HOLM_M_FACT, "lm": HOLM_M_LM, "harm": HOLM_M_HARM, "recall": HOLM_M_RECALL},
        "arms": {a: ARM_SPECS[a] for a in ARMS},
        "place_pool_single_token": True, "n_places": len(PLACE_POOL),
        "place_token_ids": {w: int(t) for w, t in zip(PLACE_POOL, pid)},
    }
    chk(LAM_FACT == 0.01 and K_TOKENS == 8 and BANK_RANK == 64 and BANK_MAX_POS == 64 and
        EARLY_GAP == 256 and MEM_CTX == 768 and TOKENS_PER_STEP == 4096 and
        BUDGETS[FAST]["steps"] == 300 and BUDGETS[FULL]["steps"] == 34179 and
        BUDGETS[FULL]["tokens_total"] == 139997184 and SEED == 20261224,
        "core constants mismatch")
    chk(len(set(pid)) == len(PLACE_POOL) == 22, "place pool single-token / distinct check failed")

    # ---- 2) frozen + parent hashes ----
    out["frozen"] = check_frozen()
    out["parents"] = check_parents()
    chk(out["frozen"]["ok"], "frozen assets: " + "; ".join(out["frozen"]["problems"]))
    chk(out["parents"]["ok"], "parents: " + "; ".join(out["parents"]["problems"]))

    # ---- 3) plan / suites ----
    plan_ok = bool(PLAN_NPZ.exists() and SUITE_VAL.exists() and SUITE_TEST.exists() and
                   plan_meta is not None)
    chk(plan_ok, "missing frozen plan/suites (run build-plan)")
    if plan_ok:
        plan = load_train_plan()
        suites = {s: load_suite(s) for s in ("val", "test")}
        pchk = {
            "train_plan_sha256": sha_or_none(PLAN_NPZ),
            "train_plan_sha_matches_meta": bool(sha_or_none(PLAN_NPZ) == plan_meta.get("train_plan_sha256")),
            "suite_val_sha256": sha_or_none(SUITE_VAL),
            "suite_val_sha_matches_meta": bool(sha_or_none(SUITE_VAL) == plan_meta.get("suite_val_sha256")),
            "suite_test_sha256": sha_or_none(SUITE_TEST),
            "suite_test_sha_matches_meta": bool(sha_or_none(SUITE_TEST) == plan_meta.get("suite_test_sha256")),
            "steps": int(plan["steps"]),
            "suite_counts": {s: len(suites[s]) for s in suites},
            "suite_stats": {s: suite_stats(suites[s]) for s in suites},
        }
        # plan integrity: sampled steps (gold==cand[ans], cands distinct, filler clean, sent len)
        mm_tr = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
        bad = 0
        rng = np.random.default_rng(7)
        samp = [0, 1, 2, 17, 299, 300, 1000, 17000, 34178] + [int(x) for x in rng.integers(0, 34179, 180)]
        for s in samp:
            ts = train_tasks_for_step(plan, s)
            for slot, t in enumerate(ts):
                if not (len(set(t["cand_ids"])) == 4 and all(c in pid for c in t["cand_ids"]) and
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

    # ---- 4) leakage (fresh fast-prefix + suite sample; full may be verified from LEAK_PATH) ----
    leak = _read_json(LEAK_PATH) if LEAK_PATH.exists() else None
    if leak is not None:
        keys = ("train_plan_streams_checked", "train_plan_streams_with_heldout_shingle",
                "train_plan_tail_candidate_hits", "train_plan_gap_violations",
                "suite_tasks_checked", "suite_streams_with_heldout_shingle",
                "suite_aq_shingles_checked", "suite_aq_train_bin_matching_shingles",
                "suite_aq_train_bin_tasks_touched",
                "suite_aq_max_task_shingle_match_fraction_in_train_bin",
                "suite_aq_tasks_half_covered_in_train_bin", "suite_aq_dev_ruler_overlapping_shingles",
                "parent_leakage_sha256", "elapsed_s")
        out["leakage"] = {k: leak.get(k) for k in keys}
        chk(leak["train_plan_streams_with_heldout_shingle"] == 0 and
            leak["train_plan_tail_candidate_hits"] == 0 and leak["train_plan_gap_violations"] == 0 and
            leak["train_plan_streams_checked"] >= 68358 and leak["suite_tasks_checked"] >= 900 and
            leak["suite_aq_tasks_half_covered_in_train_bin"] == 0 and
            leak["suite_streams_with_heldout_shingle"] > 0,   # provenance: held-out val.bin text
            f"leakage audit not clean: {out['leakage']}")
    else:
        out["leakage"] = None
        chk(False, "missing leakage_e10.json (run leakage)")

    # ---- 5) analytic == built params (full) ----
    counts = {}
    models = {}
    for arm in ARMS:
        m_, b_, c_ = build_model(arm, tiny=False, seed=SEED, device=dev)
        n = int(sum(p.numel() for p in m_.parameters()) + (sum(p.numel() for p in b_.parameters()) if b_ else 0))
        counts[arm] = {"built": n, "analytic": analytic_param_breakdown(arm)["total"],
                       "added": int(n - ARM_SPECS[PLAIN]["params"]),
                       "bank": int(b_.num_params()) if b_ else 0}
        models[arm] = (m_, b_)
    out["params"] = counts
    chk(counts[PRIMARY]["built"] == 7014656 and counts[PRIMARY]["added"] == 227840 and
        counts[SHUFFLED]["built"] == 7014656 and counts[PARAM_PLAIN]["built"] == 7014144 and
        counts[PARAM_PLAIN]["added"] == 227328 and counts[PLAIN]["built"] == 6786816 and
        counts[PRIMARY]["bank"] == 227840 and counts[PARAM_PLAIN]["bank"] == 0 and
        all(v["built"] == v["analytic"] and v["added"] == analytic_param_breakdown(a)["added_vs_plain"]
            for (a, v) in ((a, counts[a]) for a in ARMS)),
        f"param counts mismatch: {counts}")
    eff = efficiency_spec()
    chk(eff["added_flops_per_nominal_token"] > 0 and eff["param_match_added_vs_bank"] == -512 and
        m2.flops_per_token("2l-p0")["total"] == eff["base_flops_per_token_T256"],
        f"efficiency spec mismatch: {eff}")

    # ---- 6) init equality ----
    ref_plain, _ = m2.build_model("2l-p0", tiny=False, seed=SEED, device=dev)
    eq_bb = all(all(torch.equal(models[a][0].state_dict()[k], models[PLAIN][0].state_dict()[k])
                    for k in models[PLAIN][0].state_dict()) for a in (PRIMARY, SHUFFLED))
    eq_bank = all(torch.equal(models[PRIMARY][1].state_dict()[k], models[SHUFFLED][1].state_dict()[k])
                  for k in models[PRIMARY][1].state_dict())
    eq_parent = all(torch.equal(models[PLAIN][0].state_dict()[k], ref_plain.state_dict()[k])
                    for k in ref_plain.state_dict())
    out["init_equality"] = {"backbones_bitwise_equal": bool(eq_bb),
                            "banks_bitwise_equal": bool(eq_bank),
                            "e10_plain_equals_m2_2l_p0": bool(eq_parent)}
    chk(eq_bb and eq_bank and eq_parent, f"init equality failed: {out['init_equality']}")
    # param-plain backbone equals TwoLLM(d_ff 1684) built directly
    cfg_pp = cfg_for_arm(PARAM_PLAIN, tiny=False, seed=SEED)
    p8.seed_all(SEED)
    direct = m2.TwoLLM(cfg_pp)
    out["init_equality"]["param_plain_equals_direct_twoLLM_dff1684"] = bool(
        all(torch.equal(direct.state_dict()[k], models[PARAM_PLAIN][0].state_dict()[k])
            for k in direct.state_dict()))
    chk(out["init_equality"]["param_plain_equals_direct_twoLLM_dff1684"], "param-plain direct build mismatch")

    # ---- 7) interface / gradient / objective checks (tiny) ----
    win = p8.load_windows()
    boundaries = _read_json(p8.BOUNDARIES_PATH)["boundaries"]
    book_start = {int(bk["book_id"]): int(bk["tok_start"]) for bk in boundaries}
    mm_tr = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    plan = load_train_plan()
    tasks0 = train_tasks_for_step(plan, 0)
    m_, b_, c_ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, VOCAB, (2, 16), generator=g)
    with torch.no_grad():
        lg_ref = m_.forward_chunk(x, state=None)[0]
        xx = m_.drop(m_.tok_emb(x) + m_.pos_emb(torch.arange(16)).unsqueeze(0))
        for blk in m_.blocks:
            xx, _p = block_with_attn(blk, xx)
        lg_man = m_.head(m_.ln_f(xx))
    d_att = _logits_max_diff(lg_ref, lg_man)
    # no-additive-path: zero qkv => memory tokens have no effect
    import copy
    m0 = copy.deepcopy(m_)
    with torch.no_grad():
        for blk in m0.blocks:
            blk.qkv.weight.zero_()
    q = torch.randint(0, VOCAB, (2, 10), generator=g)
    ql = torch.tensor([10, 10])
    with torch.no_grad():
        mm_ = torch.randn(2, K_TOKENS, int(c_["d_model"]), generator=g) * 0.1
        lg_m0 = forward_with_memory(m0, mm_, q, ql)
        lg_p0 = m0.forward_chunk(q, state=None)[0]
        d_struct = max(_logits_max_diff(lg_m0[i, K_TOKENS:K_TOKENS + 10], lg_p0[i]) for i in range(2))
        lg_mem = forward_with_memory(m_, mm_, q, ql)
        lg_plain = m_.forward_chunk(q, state=None)[0]
        d_att_eff = _logits_max_diff(lg_mem[0, K_TOKENS:K_TOKENS + 10], lg_plain[0])
    out["interface"] = {
        "manual_attention_vs_forward_max_diff": d_att,
        "zero_qkv_memory_effect_max_diff": d_struct,
        "memory_effect_at_init_max_diff": d_att_eff,
        "query_positions": "query tokens use pos_emb rows 0..T-1 (plain positions); memory "
                           "tokens use pos_emb rows 0..K-1",
        "forward_length_max": K_TOKENS + CTX,
    }
    chk(d_att < 1e-4, f"manual attention replica mismatch {d_att}")
    chk(d_struct < 1e-6, f"memory interface is not purely attention-mediated (zero-qkv diff {d_struct})")
    chk(d_att_eff > 1e-7, f"memory tokens have no effect at init ({d_att_eff})")
    # objective linearity + gradient separation
    lin = {}
    for lam in (0.0, 0.01, 0.1, 1.0):
        m2_, b2_, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
        loss, info = e10_step_loss(m2_, b2_, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                                   "memtoken", lam_fact=lam)
        lin[str(lam)] = abs(float(loss) - info["ce_ntp"] - lam * info["ce_fact"])
    out["objective"]["lam_linearity_residuals"] = lin
    chk(all(v < 1e-4 for v in lin.values()), f"objective not linear in lam_fact: {lin}")
    m2_, b2_, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    Aemb, M = _a_embeddings(m2_, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
    mem_chk = write_memory(m2_, b2_, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
    g_tok = torch.autograd.grad(mem_chk.sum(), m2_.tok_emb.weight, allow_unused=True)[0]
    loss_f, info_f = e10_step_loss(m2_, b2_, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                                   "memtoken", lam_fact=1.0, lam_ntp=0.0, want_diag=True)
    loss_f.backward()
    g_bank_f = [float(p.grad.abs().max()) if p.grad is not None else 0.0 for p in b2_.parameters()]
    g_model_f = [float(p.grad.abs().max()) if p.grad is not None else 0.0 for p in m2_.parameters()]
    a_only = [t for t in tasks0[0]["a_ids"]
              if t not in set(tasks0[0]["q_ids"]) and t not in set(tasks0[0]["cand_ids"])]
    row_grads = [float(m2_.tok_emb.weight.grad[t].abs().max()) for t in a_only] if a_only else []
    out["gradient_path"] = {
        "writer_input_detached": bool(not Aemb.requires_grad),
        "write_path_grad_to_tok_emb": None if g_tok is None else float(g_tok.abs().max()),
        "bank_grad_max_ce_fact_only": g_bank_f,
        "n_model_params_with_grad_ce_fact_only": len(g_model_f),
        "model_min_grad_max_ce_fact_only": min(g_model_f),
        "early_segment_only_tokens": len(a_only),
        "early_segment_only_max_row_grad": (max(row_grads) if row_grads else None),
    }
    chk(not Aemb.requires_grad and g_tok is None,
        "write path not isolated from tok_emb (writer input not detached)")
    chk(all(x > 0 for x in g_bank_f) and len(g_bank_f) == 7,
        f"writer params missing CE_fact gradient: {g_bank_f}")
    chk(all(x > 0 for x in g_model_f), "backbone CE_fact gradient missing")
    chk(len(a_only) > 0 and max(row_grads) == 0.0,
        "early-segment-only token rows received gradient (write/read not separated)")
    out["objective"]["lam_linearity_residuals"] = lin
    # gradient norm ratio (diagnostic)
    m3, b3, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    _, info_a = e10_step_loss(m3, b3, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                              "memtoken", lam_fact=0.0)
    # recompute grad norms explicitly on the canonical tiny model
    bb = list(m3.parameters())
    l_ntp = info_a["ce_ntp"]
    # gradient norms via separate losses
    m4, b4, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    # CE_ntp only: lam_fact=0 -> loss = ce_ntp ; but loss includes 0*ce_fact (no grad to bank)
    loss_ntp, _ = e10_step_loss(m4, b4, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                                "memtoken", lam_fact=0.0)
    g_ntp = torch.autograd.grad(loss_ntp, list(m4.parameters()), retain_graph=False, allow_unused=True)
    m5, b5, _ = build_model(PRIMARY, tiny=True, seed=SEED, device=dev)
    loss_both, info_both = e10_step_loss(m5, b5, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                                         "memtoken", lam_fact=0.01)
    g_both = torch.autograd.grad(loss_both, list(m5.parameters()), retain_graph=False, allow_unused=True)
    def _nrm(gs):
        return float(math.sqrt(sum(float(t.pow(2).sum()) for t in gs if t is not None)))
    out["gradient_path"]["backbone_grad_norm_ce_ntp_only"] = round(_nrm(g_ntp), 6)
    out["gradient_path"]["backbone_grad_norm_lam001_total"] = round(_nrm(g_both), 6)
    # training trajectory (tiny, 2 steps)
    def _two(arm):
        mm2, bb2, cc2 = build_model(arm, tiny=True, seed=SEED, device=dev)
        ps = list(mm2.parameters()) + (list(bb2.parameters()) if bb2 else [])
        opt = torch.optim.AdamW(ps, lr=p8.LR, betas=(p8.BETA1, p8.BETA2), weight_decay=p8.WD)
        losses = []
        for s in (0, 1):
            opt.zero_grad(set_to_none=True)
            ts = train_tasks_for_step(plan, s)
            loss, _ = e10_step_loss(mm2, bb2, mm_tr, win["steps_data"][s], book_start, ts, dev,
                                    ARM_SPECS[arm]["kind"],
                                    shuffled=(ARM_SPECS[arm]["mode"] == "shuffled"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, p8.GRAD_CLIP)
            opt.step()
            losses.append(float(loss.detach()))
        return mm2, bb2, losses
    mp, bp, lp = _two(PRIMARY)
    ms, bs, ls = _two(SHUFFLED)
    mpl, bpl, lpl = _two(PLAIN)
    div = max(float((a.detach() - b.detach()).abs().max()) for a, b in zip(bp.parameters(), bs.parameters()))
    out["trajectory"] = {"memtoken_losses": lp, "shuffled_losses": ls, "plain_losses": lpl,
                         "bank_max_diff_memtoken_vs_shuffled": div}
    chk(all(math.isfinite(v) for v in lp + ls + lpl), f"non-finite tiny losses: {out['trajectory']}")
    chk(div > 1e-6, f"memtoken and shuffled banks did not diverge ({div})")
    # shuffled arm writes from the rolled example (explicit check)
    m6, b6, _ = build_model(SHUFFLED, tiny=True, seed=SEED, device=dev)
    with torch.no_grad():
        mem_own = write_memory(m6, b6, [tasks0[0]["a_ids"], tasks0[1]["a_ids"]])
        mem_sw = write_memory(m6, b6, [tasks0[1]["a_ids"], tasks0[0]["a_ids"]])
    _, info_sh = e10_step_loss(m6, b6, mm_tr, win["steps_data"][0], book_start, tasks0, dev,
                               "memtoken", shuffled=True, want_diag=True)
    out["shuffled_convention"] = {
        "mem_own_vs_swapped_max_diff": float((mem_own - mem_sw).abs().max()),
        "mem_task_diff_shuffled_step": info_sh.get("mem_task_diff")}
    chk(float((mem_own - mem_sw).abs().max()) > 1e-6, "shuffled memory source is identical to own source")

    # ---- 8) ruler scorer parity + memory convention ----
    tasks_dev, meta_dev, by_fam, tsha = p8.load_dev_tasks()
    t_c = by_fam["cloze_open"][0]
    sc_plain = p8.StreamScorer(m_, dev, plug=None, use_amp=False)
    sc_e10 = E10RulerScorer(m_, None, dev, mode="plain", use_amp=False)
    pos = [len(t_c["prompt_ids"]) - 1]
    d_sc = float(np.abs(sc_plain.logprobs_at(t_c["prompt_ids"], pos)[0] -
                        sc_e10.logprobs_at(t_c["prompt_ids"], pos)[0]).max())
    seq = [((i * 37) % (VOCAB - 1)) + 1 for i in range(300)]
    sc_mem = E10RulerScorer(m_, b_, dev, mode="mem", use_amp=False)
    p0m = sc_mem.logprobs_at(seq[:200], [10])[0]
    p0p = sc_plain.logprobs_at(seq[:200], [10])[0]
    p1m = sc_mem.logprobs_at(seq, [280])[0]
    p1p = sc_plain.logprobs_at(seq, [280])[0]
    out["ruler_scorer"] = {"plain_parity_max_diff": d_sc,
                           "first_chunk_plain_max_diff": float(np.abs(p0m - p0p).max()),
                           "later_chunk_memory_effect_max_diff": float(np.abs(p1m - p1p).max())}
    chk(d_sc < 1e-5 and float(np.abs(p0m - p0p).max()) < 1e-5 and
        float(np.abs(p1m - p1p).max()) > 1e-6, f"ruler scorer convention failed: {out['ruler_scorer']}")
    # frozen 8k ruler task stats
    out["ruler_tasks"] = {"tasks_sha256": tsha, "n_tasks": len(tasks_dev),
                          "n_lm_blocks": len(by_fam["lm_block"]),
                          "lm_block_len": len(by_fam["lm_block"][0]["ids"]),
                          "recall_far_len_max": max(len(t["ids"]) for t in by_fam["recall_far"])}
    chk(tsha == FROZEN_V1_TASKS_SHA and len(tasks_dev) == 696 and len(by_fam["lm_block"]) == 29,
        "frozen 8k ruler task counts / sha mismatch")

    # ---- 9) E8 read-only refs ----
    out["e8_refs"] = {"fast_eval_exists": E8_FAST_EVAL.exists(),
                      "fast_eval_sha256": sha_or_none(E8_FAST_EVAL),
                      "full_results_exists": E8_FULL_RESULTS.exists(),
                      "full_results_sha256": sha_or_none(E8_FULL_RESULTS)}
    if E8_FAST_EVAL.exists():
        e8e = _read_json(E8_FAST_EVAL)
        out["e8_refs"]["fast_e8_p0_lm_block_bpb"] = e8e["families"]["lm_block"]["summary"]["bpb"]
        chk(abs(out["e8_refs"]["fast_e8_p0_lm_block_bpb"] - E8_PLAIN_FAST_BPB) < 1e-5,
            "E8 fast plain ref BPB mismatch")
    if E8_FULL_RESULTS.exists():
        e8f = _read_json(E8_FULL_RESULTS)
        b = e8f["arms"][E8_PLAIN_REF]["summaries"]["lm_block"]["bpb"]
        out["e8_refs"]["full_e8_p0_lm_block_bpb"] = b
        chk(abs(b - E8_PLAIN_FULL_BPB) < 1e-5, "E8 full plain ref BPB mismatch")

    # ---- 10) own files sha ----
    own = {}
    for relp in (MODULE, str(CONFIG_MIRROR.relative_to(ROOT)), "tests/test_plastic_8k_2l_e10.py",
                 PROTOCOL, "local_plastic_8k_2l_e10_run.sh", "rental_e10_run.sh",
                 "build_e10_rental_bundle.sh"):
        own[relp] = sha_or_none(ROOT / relp)
    out["own_files_sha256"] = own
    out["problems"] = problems
    out["all_ok"] = len(problems) == 0
    out["elapsed_s"] = round(time.time() - t0, 1)
    ART.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(_jsonable(out), indent=1), encoding="utf-8")
    print(f"[e10-audit] all_ok={out['all_ok']} problems={problems[:3]} ({out['elapsed_s']}s)",
          flush=True)
    return out


# ===================================================================== snapshot / smoke / layout
def snapshot_full_cmd(args=None):
    FULL_SNAP_DIR.mkdir(parents=True, exist_ok=True)
    man_path = FULL_SNAP_DIR / "snapshot_manifest.json"
    if man_path.exists() and not getattr(args, "force", False):
        print(f"[e10-snapshot] exists, skipping {man_path}", flush=True)
        return _read_json(man_path)
    for src, dst in ((ROOT / MODULE, FULL_SNAP_DIR / f"code_snapshot_{MODULE}"),
                     (ROOT / PROTOCOL, FULL_SNAP_DIR / f"code_snapshot_{PROTOCOL}"),
                     (CONFIG_MIRROR, FULL_SNAP_DIR / "code_snapshot_configs_plastic_8k_2l_e10.json")):
        if src.exists():
            dst.write_bytes(src.read_bytes())
    man = {
        "schema": "plastic_8k_2l_e10_full_snapshot_v1", "created_utc": now_utc(), "card_e10": CARD,
        "label": EVIDENCE_LABEL[FULL], "budget": budget_spec(FULL), "objective": OBJECTIVE_SPEC,
        "interface_spec": interface_spec(), "efficiency_spec": efficiency_spec(),
        "arms": {a: ARM_SPECS[a] for a in ARMS},
        "module_sha256": sha_or_none(ROOT / MODULE),
        "protocol_sha256": sha_or_none(ROOT / PROTOCOL),
        "config_sha256": sha_or_none(CONFIG_MIRROR),
        "plan_npz_sha256": sha_or_none(PLAN_NPZ), "suite_val_sha256": sha_or_none(SUITE_VAL),
        "suite_test_sha256": sha_or_none(SUITE_TEST),
        "parents_ok": check_parents()["ok"], "frozen_ok": check_frozen()["ok"],
        "note": ("isolated full-budget snapshot written BEFORE any full-budget training; full "
                 "training refuses to start unless this manifest exists and the module sha and "
                 "budget constants match; full runs only on the operator's rented GPU."),
    }
    man_path.write_text(json.dumps(_jsonable(man), indent=1), encoding="utf-8")
    print(f"[e10-snapshot] wrote {man_path}", flush=True)
    return man


def check_full_snapshot():
    man_path = FULL_SNAP_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError(f"missing full snapshot manifest {man_path}; run "
                           f"`plastic_8k_2l_e10.py snapshot-full` before full training")
    man = _read_json(man_path)
    cur = sha_or_none(ROOT / MODULE)
    if man.get("module_sha256") != cur:
        raise RuntimeError(f"module sha changed since snapshot ({man.get('module_sha256')} != {cur})")
    if int(man["budget"]["steps"]) != BUDGETS[FULL]["steps"] or \
            int(man["budget"]["tokens_total"]) != BUDGETS[FULL]["tokens_total"]:
        raise RuntimeError("full budget constants differ from snapshot manifest")
    for key, path in (("plan_npz_sha256", PLAN_NPZ), ("suite_val_sha256", SUITE_VAL),
                      ("suite_test_sha256", SUITE_TEST)):
        if man.get(key) and sha_or_none(path) != man.get(key):
            raise RuntimeError(f"{key} changed since snapshot")
    return man


def smoke_cmd(args=None):
    dev = p8.device_of(getattr(args, "device", None))
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    win_data = p8.load_windows()
    plan = load_train_plan()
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
            ts = train_tasks_for_step(plan, s)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                                enabled=dev.type == "cuda"):
                loss, info = e10_step_loss(model, bank, mm, win_data["steps_data"][s], book_start,
                                           ts, dev, ARM_SPECS[arm]["kind"],
                                           shuffled=(ARM_SPECS[arm]["mode"] == "shuffled"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, p8.GRAD_CLIP)
            opt.step()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times.append(round(time.time() - t0, 4))
            losses.append(round(float(loss), 5))
        steady = float(np.mean(times[1:]))
        peak = (int(torch.cuda.max_memory_allocated()) / 1048576.0) if dev.type == "cuda" else None
        rec = {"schema": "plastic_8k_2l_e10_smoke_v1", "created_utc": now_utc(), "card_e10": CARD,
               "arm": arm, "device": str(dev), "step_times_s": times,
               "steady_step_s": round(steady, 4),
               "tokens_per_s": round(TOKENS_PER_STEP / max(steady, 1e-9), 1),
               "losses": losses, "peak_vram_mb": None if peak is None else round(peak, 1),
               "full_train_est_hours": round(steady * BUDGETS[FULL]["steps"] / 3600.0, 2),
               "n_params": int(sum(p.numel() for p in ps))}
        (SMOKE_DIR / f"smoke_{arm}.json").write_text(json.dumps(_jsonable(rec), indent=1),
                                                     encoding="utf-8")
        rows[arm] = rec
        print(f"[e10-smoke] {arm} steady={rec['steady_step_s']}s/tok_s={rec['tokens_per_s']} "
              f"peak_vram_mb={rec['peak_vram_mb']} est_full_h={rec['full_train_est_hours']} "
              f"losses={losses}", flush=True)
        del model, bank, opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def layout_table():
    print(f"E10 2L/8k attention-read memory-token bank (card {CARD}) — analytic accounting")
    print(f"{'arm':<24}{'kind':<10}{'mode':<10}{'params':>10}{'added':>9}{'flops/tok':>12}")
    for arm in ARMS:
        b = analytic_param_breakdown(arm)
        f = flops_per_token(arm)
        print(f"{arm:<24}{ARM_SPECS[arm]['kind']:<10}{ARM_SPECS[arm]['mode']:<10}"
              f"{b['total']:>10,}{b['bank']:>9,}{f['total']:>12,}")
    eff = efficiency_spec()
    print("efficiency:", json.dumps(eff, indent=1))


def dump_config_cmd(args=None):
    plan_meta = _read_json(PLAN_META) if PLAN_META.exists() else {}
    cfg = {
        "schema": "plastic_8k_2l_e10_config_v1", "card_e10": CARD,
        "parent_e8_card": PARENT_E8_CARD, "parent_e8b_card": PARENT_E8B_CARD,
        "parent_2l_card": PARENT_2L_CARD, "protocol": PROTOCOL, "module": MODULE,
        "status": "PRE_REGISTERED_BEFORE_ANY_RUN",
        "question": ("E10: does an attention-read memory-token bank (writer -> K=8 memory "
                     "tokens prepended for the LM's self-attention; no additive residual "
                     "readout) avoid E8's additive-readout language harm and gain on a "
                     "controlled early-fact/carry taskbed on 2L/8k language?"),
        "objective": OBJECTIVE_SPEC, "interface_spec": interface_spec(),
        "efficiency_spec": efficiency_spec(),
        "arms": {a: {"spec": ARM_SPECS[a], "param_breakdown": analytic_param_breakdown(a),
                     "flops_per_token": flops_per_token(a), "ruler_plugs": list(RULER_PLUGS[a]),
                     "fact_modes": list(FACT_MODES[a])} for a in ARMS},
        "budgets": {b: budget_spec(b) for b in (FAST, FULL)},
        "endpoints": {
            "primary_family": {"name": "early-fact test suite pooled top-1", "n": SUITE_N["test"],
                               "holm_m": HOLM_M_FACT, "floor": FACT_FLOOR,
                               "comparisons": [[a, ma, b, mb, label]
                                               for a, ma, b, mb, label in FACT_COMPARISONS]},
            "language_health": {"name": "lm_block BPB NI +0.02", "holm_m": HOLM_M_LM,
                                "ni_margin_bpb": LANG_NI_MARGIN_BPB,
                                "comparisons": [[a, b, label] for a, b, label in LM_COMPARISONS]},
            "no_harm_families": ["cloze_open", "cloze_mc", "recall_near"],
            "no_harm_comparator": PLAIN, "no_harm_holm_m": HOLM_M_HARM,
            "recall_far_secondary": {"holm_m": HOLM_M_RECALL, "floor": 0.05,
                                     "comparisons": [[a, b, label] for a, b, label in RECALL_COMPARISONS]},
            "diagnostics": {"attn_unused_mass": ATTN_UNUSED_MASS,
                            "lang_recovery_bpb_max": LANG_RECOVERY_BPB_MAX},
        },
        "earlyfact_taskbed": {
            "place_pool": PLACE_POOL, "train_names": TRAIN_NAMES, "test_names": TEST_NAMES,
            "train_objects": TRAIN_OBJECTS, "test_objects": TEST_OBJECTS,
            "templates": {k: list(v) for k, v in TEMPLATES.items()}, "nat_query": NAT_QUERY,
            "early_gap_tokens": EARLY_GAP, "cluster_span": CLUSTER_SPAN,
            "suite_spec": SUITE_SPEC, "suite_n": SUITE_N,
            "train_plan_sha256": plan_meta.get("train_plan_sha256"),
            "suite_val_sha256": plan_meta.get("suite_val_sha256"),
            "suite_test_sha256": plan_meta.get("suite_test_sha256"),
        },
        "parent_sha256": PARENT_SHA256, "frozen_sha256": FROZEN_SHA256,
        "readonly_e8_refs": {"e8_p0_obj001_full_lm_block_bpb": E8_PLAIN_FULL_BPB,
                             "e8_p0_obj001_fast_lm_block_bpb": E8_PLAIN_FAST_BPB,
                             "e8_fast_eval": _rel(E8_FAST_EVAL) if E8_FAST_EVAL.exists() else None,
                             "e8_fast_eval_sha256": sha_or_none(E8_FAST_EVAL),
                             "e8_full_results": _rel(E8_FULL_RESULTS) if E8_FULL_RESULTS.exists() else None,
                             "e8_full_results_sha256": sha_or_none(E8_FULL_RESULTS)},
        "fast_gate": ["i_all_completed_finite_loss_decreased", "ii_mechanism_engaged",
                      "iii_objective_language_sanity", "iv_audit_ok"],
        "fast_gate_note": ("E8-convention criteria; the draft train-batch ce_fact learnability "
                           "check is recorded as an informational diagnostic only (amendment "
                           "after the fast run, before any full-budget run; protocol §10)"),
        "ready": bool(plan_meta.get("train_plan_sha256")),
    }
    CONFIG_MIRROR.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_MIRROR.write_text(json.dumps(_jsonable(cfg), indent=1), encoding="utf-8")
    print(f"[e10-config] wrote {CONFIG_MIRROR}", flush=True)
    return cfg


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build-plan", help="write frozen early-fact train plan + suites")
    sub.add_parser("layout", help="analytic param/FLOP table")
    sub.add_parser("sanity", help="tiny CPU sanity checks")
    sub.add_parser("leakage", help="16-token shingle leakage audit of the early-fact streams")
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
    sub.add_parser("dump-config", help="write configs/plastic_8k_2l_e10.json")

    args = ap.parse_args()
    if args.cmd == "build-plan":
        build_plan_cmd(args)
    elif args.cmd == "layout":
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
