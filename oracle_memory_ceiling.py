"""oracle_memory_ceiling.py — E1 oracle-memory ceiling (card t_d0b7cb05).

Question: can the 2L/8k minimal-cortex model exploit a **directly supplied target span** (an
oracle copy / associative task that a plain 2-layer attention model can solve by copying)?
This separates "the backbone/objective cannot use supplied memory" from "memory delivery /
selectivity is the bottleneck" before more gate/consolidation work (see
`neuroscience_memory_review.md` E1 and `oracle_memory_ceiling_protocol.md`).

Task (8k tokenizer, ctx 256; all markers are single vocab ids absent from train.bin and the 29
dev books — 0/0 occurrences):

    [ A (120 tokens) ] [KEY=149] [ slot (L tokens) ] [QUERY=150] [ A (120 tokens) ] [ANS=151]
        -> target span T (L in {1,2,3})   (prompt len 243+L, example len 243+2L <= 249)

Conditions (same A, same T, same positions):
  oracle      slot = T                     (true target span supplied in context)
  wrong_book  slot = W, L tokens from a different book, W != T
  shuffled    slot = perm(T)               (L=2 swap; L=3 left rotation; perm(T) != T enforced;
                                            L=1 has no non-identity permutation -> excluded
                                            from the shuffled comparison)
  none        slot = [PAD=152] * L         (no oracle span; true no-memory baseline)

Plans (frozen before any run; source train.bin only for training, 29 dev books eval-only):
  train plan  N_TRAIN_EP_MID = 4,883*8 = 39,064 training episodes + 64 probe episodes
              (probe never trained on) = 39,128; L uniform {1,2,3}; fast uses 0..2,399.
  dev plan    29 books x 12 = 348 held-out examples (4 per L per book; L>=2 subset 232).

Arms (unchanged parent 2L models via plastic_8k_2l.build_model(base_arm, seed=20261224)):
  oracle-2l-p0            base 2l-p0            6,786,816 params (plain; PRIMARY falsification arm)
  oracle-2l-p1            base 2l-p1            7,574,800 params (bio fill, unchanged plastic math)
  oracle-2l-p1-replace    base 2l-p1-replace    6,590,216 params (bio replace; optional, <= 3 arms)

Training (50/50 token mix; 4,096 tokens/step = same as parent):
  8 frozen parent NTP windows (runs/gs8k_dev/windows.json, same order) + 8 oracle episodes
  (single 256-token chunk each, fresh state). Loss = CE_ntp + 1.0 * CE_oracle_answer (mean CE
  over the answer-span token positions, teacher-forced). AdamW 5e-4 -> 5e-5 cosine, betas
  (0.9, 0.95), wd 0.1, grad clip 1.0, bf16 autocast on CUDA, fp32 plastic math.
  fast (pre-registered)    300 steps x 4,096 = 1,228,800 tokens, warmup 30  (smoke only)
  mid  (NOT pre-registered) 4,883 steps x 4,096 = 20,000,768 tokens, warmup 300, isolated
                            snapshot under runs/oracle_memory_ceiling/exploratory_mid_snapshot/

Primary mechanism check (per arm, held-out 348 dev examples, span-exact top-1):
  P1 oracle - wrong_book (all 348)   P2 oracle - shuffled (L>=2, 232)   P3 oracle - none (all 348)
  Holm m=3; cleared iff diff > 0 AND book-cluster bootstrap 95% CI lower > 0 AND task
  bootstrap 95% CI lower > 0 AND Holm-adjusted exact two-sided McNemar p < 0.05.
  Arm verdict: ORACLE_MEMORY_USABLE / ORACLE_MEMORY_PARTIAL / ORACLE_MEMORY_NOT_USABLE.

Subcommands
  plan        build deterministic train/dev plans + config mirror (pre-registered, before any run)
  leakage     16-token shingle audit of all 4 condition streams vs the 29 dev books (expect 0)
  train       --arm <arm> [--budget fast|mid] [--resume] [--max-steps N] [--max-seconds S]
  eval        --arm <arm> [--budget fast|mid] [--plug ...] [--skip-ruler|--skip-oracle]
  summarize   --budget fast|mid -> oracle_memory_ceiling_results_<budget>.{json,md}
  smoke       GPU step-time / VRAM smoke (<= 3 min)
  sanity      tiny 2-layer loss-decrease + gate gradient check
  layout      analytic params / FLOPs table + task format

Parent modules `plastic_8k.py`, `plastic_8k_2l.py`, `plastic_8k_2l_gate.py` are NOT modified.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plastic_8k as p8  # noqa: E402  frozen parent pilot module (not modified)
import plastic_8k_2l as m2  # noqa: E402  frozen 2L pilot module (not modified)
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
CARD = "t_d0b7cb05"
PARENT_CARD = "t_247094ac"
PROTOCOL = "oracle_memory_ceiling_protocol.md"

ART = ROOT / "runs" / "oracle_memory_ceiling"
SMOKE_DIR = ART / "smoke"
TRAIN_PLAN_PATH = ART / "train_plan.npz"
TRAIN_PLAN_META = ART / "train_plan_meta.json"
DEV_PLAN_PATH = ART / "dev_plan.npz"
DEV_PLAN_META = ART / "dev_plan_meta.json"
LEAKAGE_PATH = ART / "leakage_oracle.json"
CONFIG_MIRROR = ROOT / "configs" / "oracle_memory_ceiling.json"
MID_SNAPSHOT_DIR = ART / "exploratory_mid_snapshot"

FAST = "fast"
MID = "mid"
DEFAULT_BUDGET = FAST
BUDGET_ORDER = (FAST, MID)

SEED = 20261224
DATA_SEED = p8.DATA_SEED
CTX = p8.CTX                    # 256
VOCAB = p8.VOCAB                # 8192
NTP_SLOTS = 8                   # frozen parent NTP windows per step
EP_SLOTS = 8                    # oracle episodes per step (each one 256-token chunk)
TOKENS_PER_STEP = NTP_SLOTS * CTX + EP_SLOTS * CTX   # 4096 = 50/50 NTP/episode token mix

# --- task format (pre-registered) ---------------------------------------------------
CTX_A_LEN = 120
TARGET_LENS = (1, 2, 3)
TRAIN_L_PROBS = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
DEV_L_PER_BOOK = (1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3)
DEV_EXAMPLES_PER_BOOK = len(DEV_L_PER_BOOK)          # 12
N_DEV_BOOKS = 29
N_DEV_EXAMPLES = N_DEV_BOOKS * DEV_EXAMPLES_PER_BOOK  # 348

# marker ids: single vocab tokens with 0 occurrences in train.bin (49,219,644 tokens) and in the
# 29 dev books (6,376,710 tokens); re-verified at plan build.
M_KEY, M_QUERY, M_ANS, M_PAD = 149, 150, 151, 152
MARKER_IDS = (M_KEY, M_QUERY, M_ANS, M_PAD)
PERM_CODE = {1: 0, 2: 1, 3: 2}        # 0 identity (L=1), 1 swap (L=2), 2 left rotate (L=3)
PERM_DESC = {0: "identity (L=1: no non-identity permutation exists)", 1: "swap (L=2)",
             2: "left rotation (t2,t3,t1) (L=3)"}

# --- plans (pre-registered) -----------------------------------------------------------
N_FAST_STEPS = 300
N_MID_STEPS = 4883
N_FAST_EP = N_FAST_STEPS * EP_SLOTS       # 2,400
N_TRAIN_EP_MID = N_MID_STEPS * EP_SLOTS   # 39,064
N_PROBE = 64
N_PROBE_START = N_TRAIN_EP_MID
N_TRAIN_EP_PLAN = N_TRAIN_EP_MID + N_PROBE  # 39,128

# --- optimisation / budgets -----------------------------------------------------------
LOSS_EP_BETA = 1.0
LR = p8.LR                    # 5e-4
LR_MIN = p8.LR_MIN            # 5e-5
WD = p8.WD                    # 0.1
BETA1, BETA2 = p8.BETA1, p8.BETA2
GRAD_CLIP = p8.GRAD_CLIP
BUDGETS = {
    FAST: {"steps": N_FAST_STEPS, "warmup": 30, "log_every": 25, "probe_every": 50,
           "ckpt_every": 50, "tokens_total": N_FAST_STEPS * TOKENS_PER_STEP},
    MID: {"steps": N_MID_STEPS, "warmup": 300, "log_every": 50, "probe_every": 250,
          "ckpt_every": 250, "tokens_total": N_MID_STEPS * TOKENS_PER_STEP},
}
FAST_TRAIN_LIMIT_S = 120.0
EVIDENCE_LABEL = {
    FAST: ("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens "
           "(0.16-0.18 tok/param, far below Chinchilla); plumbing/mechanism smoke only, NOT "
           "semantic evidence. A positive/interesting signal => exploratory mid / full needed."),
    MID: ("EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens "
          "(2.64 tok/param oracle-2l-p1), isolated snapshot, NOT pre-registered: directional "
          "probe only, far below the ~140M full budget; do not treat accuracy/nulls as "
          "semantic evidence."),
}

ARM_SPECS = {
    "oracle-2l-p0": {"base": "2l-p0", "layout": "plain", "kind": "none", "d_ff": 1536,
                     "params": 6786816, "added": 0,
                     "desc": "plain 2-layer 8k attention backbone (PRIMARY falsification arm)"},
    "oracle-2l-p1": {"base": "2l-p1", "layout": "fill", "kind": "bio", "d_ff": 1536,
                     "params": 7574800, "added": 787984,
                     "desc": "bio plastic side-path after both blocks (unchanged FastWeightLayer)"},
    "oracle-2l-p1-replace": {"base": "2l-p1-replace", "layout": "replace", "kind": "bio",
                             "d_ff": 1536, "params": 6590216, "added": 393992,
                             "desc": "bio plastic block replaces block-1 attention (optional arm)"},
}
ARMS = ("oracle-2l-p0", "oracle-2l-p1", "oracle-2l-p1-replace")
FAST_ARMS = ("oracle-2l-p0", "oracle-2l-p1")
MID_ARMS = ("oracle-2l-p0", "oracle-2l-p1")
PLASTIC_ARMS = ("oracle-2l-p1", "oracle-2l-p1-replace")
PLAINS = ("oracle-2l-p0",)

CONDITIONS = ("oracle", "wrong_book", "shuffled", "none")
COMPARISONS = (("P1", "oracle", "wrong_book", "all"),
               ("P2", "oracle", "shuffled", "L>=2"),
               ("P3", "oracle", "none", "all"))
HOLM_M = len(COMPARISONS)     # 3 per arm
N_BOOT = 4000
PLUGS = ("gateoff", "gate1", "randomwrite", "stateoff")
PLUG_DESCRIPTION = {
    "gateoff": "bio coincidence gate eta := 0 (no writes, state stays zero)",
    "gate1": "bio coincidence gate eta := 1 (writes always on; tag/slow as learned)",
    "stateoff": "streaming state reset at every 256-token chunk boundary (trivial here: every "
                "oracle episode is a single 256-token chunk -> identical to learned)",
    "randomwrite": "learned gates, v vectors permuted within the chunk (rw seed 777)",
}
GATE_OPEN_MIN = 0.05
GATE_SAT_MAX = 0.95

TINY_CFG_2L = m2.TINY_CFG_2L


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    return p8.gs.sha256_file(p) if p.exists() else None


def budget_spec(budget: str) -> dict:
    if budget not in BUDGETS:
        raise ValueError(f"unknown budget {budget}")
    b = dict(BUDGETS[budget])
    b["budget"] = budget
    b["tokens_per_step"] = TOKENS_PER_STEP
    b["tokens_total"] = int(b["steps"]) * TOKENS_PER_STEP
    b["seed"] = SEED
    b["tokens_per_param_p1"] = round(b["tokens_total"] / ARM_SPECS["oracle-2l-p1"]["params"], 3)
    b["tokens_per_param_p0"] = round(b["tokens_total"] / ARM_SPECS["oracle-2l-p0"]["params"], 3)
    b["label"] = EVIDENCE_LABEL[budget]
    b["pre_registered"] = bool(budget == FAST)
    return b


def budget_dir(budget: str) -> Path:
    """fast artifacts under runs/oracle_memory_ceiling/fast; mid in an isolated snapshot dir."""
    if budget == FAST:
        return ART / "fast"
    if budget == MID:
        return MID_SNAPSHOT_DIR
    raise ValueError(budget)


def train_dir(budget: str, arm: str) -> Path:
    return budget_dir(budget) / arm


def evals_dir(budget: str) -> Path:
    return budget_dir(budget) / "evals"


def eval_tag(arm: str, plug=None) -> str:
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def results_paths(budget: str):
    return (ROOT / f"oracle_memory_ceiling_results_{budget}.json",
            ROOT / f"oracle_memory_ceiling_results_{budget}.md")


def parent_baseline_eval(base_arm: str, budget: str):
    """Parent 2L arm eval at the same budget (fast: repo runs; mid: local/archived snapshot)."""
    if budget == FAST:
        cands = [ROOT / "runs" / "plastic_8k_2l" / "fast" / "evals" / f"eval_{base_arm}.json"]
    else:
        cands = [ROOT / "_plastic_8k_2l_local" / "plastic_8k_2l" / "runs" / "plastic_8k_2l" / "mid"
                 / "evals" / f"eval_{base_arm}.json"]
        arch = ROOT / "_archive" / "local_snapshots"
        if arch.exists():
            cands += sorted(arch.glob(
                f"*/plastic_8k_2l/runs/plastic_8k_2l/mid/evals/eval_{base_arm}.json"))
    for p in cands:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")), p
    return None, cands[0]


# ==================================================================== helpers: streams
def apply_perm(T, code: int):
    T = np.asarray(T, dtype=np.int64)
    if int(code) == 0:
        return T.copy()
    if int(code) == 1:
        return T[::-1].copy()
    if int(code) == 2:
        return np.roll(T, -1).copy()
    raise ValueError(f"unknown perm code {code}")


def _has_marker(arr) -> bool:
    return any(int(t) in MARKER_IDS for t in arr)


def compose_prompt(A, slot) -> np.ndarray:
    A = np.asarray(A, dtype=np.int64)
    slot = np.asarray(slot, dtype=np.int64)
    if len(A) != CTX_A_LEN:
        raise ValueError(f"context A must be {CTX_A_LEN} tokens, got {len(A)}")
    return np.concatenate([A, np.array([M_KEY], dtype=np.int64), slot,
                           np.array([M_QUERY], dtype=np.int64), A,
                           np.array([M_ANS], dtype=np.int64)])


def answer_positions(L: int):
    """Prompt position indices whose logits predict gold[0..L-1] (ANS marker then gold prefix)."""
    a = 242 + int(L)                 # index of the ANS marker == len(prompt) - 1
    return [a + k for k in range(int(L))]


def slot_for(cond: str, T, W, perm_code: int):
    if cond == "oracle":
        return np.asarray(T, dtype=np.int64)
    if cond == "wrong_book":
        return np.asarray(W, dtype=np.int64)
    if cond == "shuffled":
        return apply_perm(T, perm_code)
    if cond == "none":
        return np.full(len(T), M_PAD, dtype=np.int64)
    raise ValueError(cond)


def make_train_chunk(prompt, gold):
    """Full 256-token training chunk (right-padded with PAD), loss positions, gold list."""
    prompt = np.asarray(prompt, dtype=np.int64)
    gold = np.asarray(gold, dtype=np.int64)
    L = int(len(gold))
    seq = np.concatenate([prompt, gold])
    if len(seq) != 243 + 2 * L or len(seq) > CTX:
        raise RuntimeError(f"bad example length {len(seq)} for L={L}")
    x = np.full(CTX, M_PAD, dtype=np.int64)
    x[:len(seq)] = seq
    pos = answer_positions(L)
    for k in range(L):
        if int(x[pos[k] + 1]) != int(gold[k]):
            raise RuntimeError("loss position misaligned with gold")
    return x, pos, [int(g) for g in gold]


def make_eval_stream(prompt, gold):
    """Teacher-forced scoring stream: prompt + gold[:-1] padded to 256; positions & gold list."""
    prompt = np.asarray(prompt, dtype=np.int64)
    gold = np.asarray(gold, dtype=np.int64)
    L = int(len(gold))
    seq = np.concatenate([prompt, gold[:-1]]) if L > 1 else prompt.copy()
    if len(seq) > CTX:
        raise RuntimeError(f"eval stream too long: {len(seq)}")
    x = np.full(CTX, M_PAD, dtype=np.int64)
    x[:len(seq)] = seq
    pos = answer_positions(L)
    for k in range(L):
        if pos[k] >= len(seq):
            raise RuntimeError(f"eval position {pos[k]} out of range (len {len(seq)})")
        if k < L - 1 and int(seq[pos[k] + 1]) != int(gold[k]):
            raise RuntimeError("eval gold prefix misaligned")
    return x, pos, [int(g) for g in gold]


def _train_conditions_from(plan, i: int, mm):
    off = int(plan["off"][i])
    L = int(plan["L"][i])
    woff = int(plan["wrong_off"][i])
    perm = int(plan["perm"][i])
    A = np.asarray(mm[off:off + CTX_A_LEN], dtype=np.int64)
    T = np.asarray(mm[off + CTX_A_LEN: off + CTX_A_LEN + L], dtype=np.int64)
    W = np.asarray(mm[woff:woff + L], dtype=np.int64)
    out = {}
    for cond in CONDITIONS:
        out[cond] = (compose_prompt(A, slot_for(cond, T, W, perm)), T)
    return out


def _dev_conditions_from(plan, i: int, dev_books, names):
    name = names[int(plan["book"][i])]
    wname = names[int(plan["wrong_book"][i])]
    arr = dev_books[name].astype(np.int64)
    warr = dev_books[wname].astype(np.int64)
    off = int(plan["off"][i])
    L = int(plan["L"][i])
    woff = int(plan["wrong_off"][i])
    perm = int(plan["perm"][i])
    A = arr[off:off + CTX_A_LEN]
    T = arr[off + CTX_A_LEN: off + CTX_A_LEN + L]
    W = warr[woff:woff + L]
    out = {}
    for cond in CONDITIONS:
        out[cond] = (compose_prompt(A, slot_for(cond, T, W, perm)), T)
    return out


def load_train_plan():
    if not TRAIN_PLAN_PATH.exists():
        raise FileNotFoundError(f"missing {TRAIN_PLAN_PATH}; run `oracle_memory_ceiling.py plan`")
    d = np.load(TRAIN_PLAN_PATH, allow_pickle=False)
    return {k: d[k] for k in d.files}


def load_dev_plan():
    if not DEV_PLAN_PATH.exists() or not DEV_PLAN_META.exists():
        raise FileNotFoundError(f"missing {DEV_PLAN_PATH}; run `oracle_memory_ceiling.py plan`")
    d = np.load(DEV_PLAN_PATH, allow_pickle=False)
    meta = json.loads(DEV_PLAN_META.read_text(encoding="utf-8"))
    return {k: d[k] for k in d.files}, meta


# =========================================================================== plan build
def marker_histogram():
    """Counts of the 4 marker ids in train.bin and all 29 dev books (expect all 0)."""
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    n = len(mm)
    tr = {int(m): 0 for m in MARKER_IDS}
    for i in range(0, n, 4_000_000):
        c = np.asarray(mm[i:i + 4_000_000])
        for m in MARKER_IDS:
            tr[int(m)] += int(np.count_nonzero(c == m))
    books = p8.load_heldout_books()
    dv = {int(m): 0 for m in MARKER_IDS}
    for arr in books.values():
        for m in MARKER_IDS:
            dv[int(m)] += int(np.count_nonzero(arr == m))
    return {"train": tr, "dev": dv, "train_tokens": int(n),
            "dev_tokens": int(sum(len(a) for a in books.values()))}


def _book_ranges(boundaries, need: int):
    out = []
    for b in boundaries:
        s = int(b["tok_start"]); e = int(b["tok_end"]) - int(need)
        if e > s:
            out.append((int(b["book_id"]), s, e))
    return out


def build_train_plan(n_plan: int | None = None, verbose: bool = True):
    """Deterministic train plan (train.bin only). Prefix property: entry i depends only on i."""
    n_plan = int(N_TRAIN_EP_PLAN if n_plan is None else n_plan)
    ART.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    _, boundaries = p8.load_boundaries()
    sh = p8.heldout_shingles()
    ranges = _book_ranges(boundaries, CTX_A_LEN + max(TARGET_LENS))
    wranges = _book_ranges(boundaries, max(TARGET_LENS))
    lens = np.asarray([e - s for _, s, e in ranges], dtype=np.float64)
    probs = lens / lens.sum()
    wlens = np.asarray([e - s for _, s, e in wranges], dtype=np.float64)
    wprobs = wlens / wlens.sum()

    off_arr = np.zeros(n_plan, dtype=np.int64)
    L_arr = np.zeros(n_plan, dtype=np.int8)
    book_arr = np.zeros(n_plan, dtype=np.int32)
    woff_arr = np.zeros(n_plan, dtype=np.int64)
    wbook_arr = np.zeros(n_plan, dtype=np.int32)
    perm_arr = np.zeros(n_plan, dtype=np.int8)
    t0 = time.time()

    def clean(seg_uint64) -> bool:
        return not p8._has_hit(sh, p8.window_hashes(seg_uint64, p8.SHINGLE_K))

    for i in range(n_plan):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, int(i)]))
        for _attempt in range(2000):
            L = int(TARGET_LENS[int(rng.choice(3, p=np.asarray(TRAIN_L_PROBS)))])
            bi = int(rng.choice(len(ranges), p=probs))
            bid, s, e = ranges[bi]
            off = int(rng.integers(s, e))
            seg = np.asarray(mm[off:off + CTX_A_LEN + L], dtype=np.uint64)
            if _has_marker(seg):
                continue
            if not clean(seg):
                continue
            T = seg[CTX_A_LEN:CTX_A_LEN + L].astype(np.int64)
            perm = PERM_CODE[L]
            if L >= 2 and np.array_equal(apply_perm(T, perm), T):
                continue
            got_w = False
            for _try in range(256):
                bj = int(rng.choice(len(wranges), p=wprobs))
                wbid, ws, we = wranges[bj]
                if wbid == bid:
                    continue
                woff = int(rng.integers(ws, we))
                W = np.asarray(mm[woff:woff + L], dtype=np.int64)
                if np.array_equal(W, T) or _has_marker(W):
                    continue
                got_w = True
                break
            if not got_w:
                continue
            off_arr[i], L_arr[i], book_arr[i] = off, L, bid
            woff_arr[i], wbook_arr[i], perm_arr[i] = woff, wbid, perm
            break
        else:
            raise RuntimeError(f"train plan build failed at index {i}")
        if verbose and (i + 1) % 5000 == 0:
            print(f"[omc-plan] train {i + 1}/{n_plan} ({time.time() - t0:.1f}s)", flush=True)

    np.savez(TRAIN_PLAN_PATH, off=off_arr, L=L_arr, book=book_arr, wrong_off=woff_arr,
             wrong_book=wbook_arr, perm=perm_arr)
    meta = {
        "schema": "oracle_memory_ceiling_train_plan_v1", "created_utc": now_utc(),
        "card": CARD, "seed": SEED, "seed_sequence": "[20261224, 1, i]",
        "source": "corpus_v2/v2_8k/train.bin train books only (runs/gs8k_dev/train_boundaries.json)",
        "n_plan": n_plan, "n_train_ep_mid": N_TRAIN_EP_MID, "n_fast_ep": N_FAST_EP,
        "n_probe": N_PROBE, "probe_start_idx": N_PROBE_START,
        "ctx_a_len": CTX_A_LEN, "target_lens": list(TARGET_LENS),
        "train_l_probs": [round(float(x), 6) for x in TRAIN_L_PROBS],
        "markers": {"key": M_KEY, "query": M_QUERY, "ans": M_ANS, "pad": M_PAD},
        "perm_code": {str(k): int(v) for k, v in PERM_CODE.items()},
        "counts_by_L": {str(L): int((L_arr[:min(n_plan, N_TRAIN_EP_MID)] == L).sum()) for L in TARGET_LENS},
        "n_books_used": int(len(np.unique(book_arr[:min(n_plan, N_TRAIN_EP_MID)]))),
        "marker_histogram": marker_histogram(),
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN),
        "boundaries_sha256": sha_or_none(p8.BOUNDARIES_PATH),
        "heldout_books_sha256": sha_or_none(p8.DEV_BOOKS_NPZ),
        "tokenizer_sha256": sha_or_none(p8.TOK_PATH),
        "plan_npz_sha256": sha_or_none(TRAIN_PLAN_PATH),
        "elapsed_s": round(time.time() - t0, 1),
    }
    TRAIN_PLAN_META.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if verbose:
        print(f"[omc-plan] wrote {TRAIN_PLAN_PATH} n={n_plan} byL={meta['counts_by_L']} "
              f"markers={meta['marker_histogram']['train']}/{meta['marker_histogram']['dev']} "
              f"({meta['elapsed_s']}s)", flush=True)
    return meta


def build_dev_plan(verbose: bool = True):
    """Deterministic held-out dev plan from the 29 dev books (eval-only; never trained on)."""
    ART.mkdir(parents=True, exist_ok=True)
    books = p8.load_heldout_books()
    names = sorted(books)
    if len(names) != N_DEV_BOOKS:
        raise RuntimeError(f"expected {N_DEV_BOOKS} dev books, got {len(names)}")
    arrs = {n: books[n].astype(np.int64) for n in names}
    n = len(names) * DEV_EXAMPLES_PER_BOOK
    book_arr = np.zeros(n, dtype=np.int16)
    off_arr = np.zeros(n, dtype=np.int64)
    L_arr = np.zeros(n, dtype=np.int8)
    wbook_arr = np.zeros(n, dtype=np.int16)
    woff_arr = np.zeros(n, dtype=np.int64)
    perm_arr = np.zeros(n, dtype=np.int8)
    idx = 0
    t0 = time.time()
    for bi, name in enumerate(names):
        arr = arrs[name]
        for j in range(DEV_EXAMPLES_PER_BOOK):
            L = int(DEV_L_PER_BOOK[j])
            rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, int(bi), int(j)]))
            hi = len(arr) - (CTX_A_LEN + L)
            for _attempt in range(1000):
                off = int(rng.integers(0, hi + 1))
                T = arr[off + CTX_A_LEN: off + CTX_A_LEN + L]
                if _has_marker(T):
                    continue
                perm = PERM_CODE[L]
                if L >= 2 and np.array_equal(apply_perm(T, perm), T):
                    continue
                got = False
                for k in range(len(names) - 1):
                    bj = (bi + 1 + k) % len(names)
                    if bj == bi:
                        continue
                    warr = arrs[names[bj]]
                    woff = int(rng.integers(0, len(warr) - L + 1))
                    W = warr[woff:woff + L]
                    if np.array_equal(W, T) or _has_marker(W):
                        continue
                    got = True
                    break
                if not got:
                    continue
                book_arr[idx], off_arr[idx], L_arr[idx] = bi, off, L
                wbook_arr[idx], woff_arr[idx], perm_arr[idx] = bj, woff, perm
                idx += 1
                break
            else:
                raise RuntimeError(f"dev plan build failed at book {name} j={j}")
    np.savez(DEV_PLAN_PATH, book=book_arr, off=off_arr, L=L_arr, wrong_book=wbook_arr,
             wrong_off=woff_arr, perm=perm_arr)
    meta = {
        "schema": "oracle_memory_ceiling_dev_plan_v1", "created_utc": now_utc(),
        "card": CARD, "seed": SEED, "seed_sequence": "[20261224, 2, book_index, j]",
        "source": "runs/gs8k_dev/heldout_books.npz (29 held-out dev books; eval only, never trained on)",
        "book_names": names, "n_examples": int(idx), "n_books": len(names),
        "examples_per_book": DEV_EXAMPLES_PER_BOOK, "l_per_book": list(DEV_L_PER_BOOK),
        "counts_by_L": {str(L): int((L_arr[:idx] == L).sum()) for L in TARGET_LENS},
        "counts_by_L_ge2": int((L_arr[:idx] >= 2).sum()),
        "ctx_a_len": CTX_A_LEN, "markers": {"key": M_KEY, "query": M_QUERY, "ans": M_ANS, "pad": M_PAD},
        "heldout_books_sha256": sha_or_none(p8.DEV_BOOKS_NPZ),
        "plan_npz_sha256": sha_or_none(DEV_PLAN_PATH),
        "elapsed_s": round(time.time() - t0, 1),
    }
    DEV_PLAN_META.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if verbose:
        print(f"[omc-plan] wrote {DEV_PLAN_PATH} n={idx} byL={meta['counts_by_L']} "
              f"L>=2={meta['counts_by_L_ge2']} ({meta['elapsed_s']}s)", flush=True)
    return meta


def write_config_mirror(tmeta=None, dmeta=None):
    tmeta = tmeta or (json.loads(TRAIN_PLAN_META.read_text(encoding="utf-8")) if TRAIN_PLAN_META.exists() else {})
    dmeta = dmeta or (json.loads(DEV_PLAN_META.read_text(encoding="utf-8")) if DEV_PLAN_META.exists() else {})
    meta_ruler = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    cfg = {
        "schema": "oracle_memory_ceiling_config_v1",
        "card": CARD, "parent_card": PARENT_CARD, "protocol": PROTOCOL,
        "question": "E1 oracle-memory ceiling: can the 2L/8k model exploit directly supplied "
                    "target spans? (exact-copy ceiling, not semantic evidence)",
        "task": {
            "markers": {"key": M_KEY, "query": M_QUERY, "ans": M_ANS, "pad": M_PAD},
            "marker_note": "single vocab ids with 0 occurrences in train.bin and all 29 dev books",
            "ctx_a_len": CTX_A_LEN, "target_lens": list(TARGET_LENS),
            "template": "A [KEY] slot [QUERY] A [ANS] -> T",
            "prompt_len_formula": "243 + L", "example_len_formula": "243 + 2L (<= 249 <= ctx 256)",
            "answer_loss_positions": "242+L .. 242+2L-1 (ANS marker then gold answer prefix)",
            "conditions": {
                "oracle": "slot = T (true target span supplied in context)",
                "wrong_book": "slot = W: same L, span from a different book (train: different train "
                              "book; dev: different dev book), W != T token-wise, must NOT be the answer",
                "shuffled": "slot = perm(T): L=2 swap, L=3 left rotation (t2,t3,t1); perm(T) != T "
                            "enforced at plan build; L=1 has no non-identity permutation -> "
                            "excluded from the shuffled comparison (L>=2 subset only)",
                "none": "slot = [PAD]*L (no oracle span; true no-memory baseline)",
            },
        },
        "train_plan": {
            "n_plan": N_TRAIN_EP_PLAN, "n_train_ep_mid": N_TRAIN_EP_MID, "n_fast_ep": N_FAST_EP,
            "n_probe": N_PROBE, "probe_start_idx": N_PROBE_START,
            "l_probs": [round(float(x), 6) for x in TRAIN_L_PROBS],
            "seed_sequence": "[20261224, 1, i]", "shingle_k": p8.SHINGLE_K,
            "source": "corpus_v2/v2_8k/train.bin only",
            "reject": "any 16-token shingle hit vs the 29 dev books; perm(T)==T; marker ids",
            "measured": {k: tmeta.get(k) for k in ("counts_by_L", "n_books_used", "marker_histogram",
                                                    "train_bin_sha256", "heldout_books_sha256",
                                                    "plan_npz_sha256")},
        },
        "dev_plan": {
            "n_examples": N_DEV_EXAMPLES, "n_books": N_DEV_BOOKS,
            "examples_per_book": DEV_EXAMPLES_PER_BOOK, "l_per_book": list(DEV_L_PER_BOOK),
            "seed_sequence": "[20261224, 2, book_index, j]",
            "source": "runs/gs8k_dev/heldout_books.npz (29 dev books) — eval only, never trained on",
            "shuffled_subset_L_ge2": int(sum(1 for L in DEV_L_PER_BOOK if L >= 2) * N_DEV_BOOKS),
            "measured": {k: dmeta.get(k) for k in ("counts_by_L", "counts_by_L_ge2",
                                                    "heldout_books_sha256", "plan_npz_sha256",
                                                    "book_names")},
        },
        "training": {
            "tokens_per_step": TOKENS_PER_STEP, "ntp_slots": NTP_SLOTS, "ep_slots": EP_SLOTS,
            "ctx": CTX, "ntp_source": "frozen parent runs/gs8k_dev/windows.json same order",
            "episode_chunk": "single 256-token chunk, fresh state (state=None)",
            "loss": "CE_ntp + 1.0 * CE_oracle_answer", "loss_ep_beta": LOSS_EP_BETA,
            "train_condition": "oracle only (no negative contexts in the loss)",
            "optimiser": "AdamW", "lr": LR, "lr_min": LR_MIN, "wd": WD,
            "betas": [BETA1, BETA2], "grad_clip": GRAD_CLIP,
            "amp": "bf16 autocast on CUDA; float32 plastic math",
            "probe_every": {"fast": BUDGETS[FAST]["probe_every"], "mid": BUDGETS[MID]["probe_every"]},
            "probe_set": "64 train-domain probe episodes (indices 39,064..39,127), never trained on",
        },
        "budgets": {b: budget_spec(b) for b in BUDGET_ORDER},
        "arms": {a: {**{k: v for k, v in ARM_SPECS[a].items()},
                     "param_breakdown": m2.analytic_param_breakdown(ARM_SPECS[a]["base"]),
                     "flops_per_token": m2.flops_per_token(ARM_SPECS[a]["base"])}
                 for a in ARMS},
        "fast_arms": list(FAST_ARMS), "mid_arms": list(MID_ARMS), "max_arms": 3,
        "primary": {
            "endpoint": "span-exact top-1 (all L gold tokens greedy-argmax exact, teacher-forced)",
            "comparisons": [{"id": cid, "diff": f"{a} - {b}", "task_set": ts}
                            for cid, a, b, ts in COMPARISONS],
            "holm_m": HOLM_M, "n_boot": N_BOOT,
            "cleared": "diff_pp > 0 AND book-cluster bootstrap 95% CI lower > 0 AND task bootstrap "
                       "95% CI lower > 0 AND Holm-adjusted exact two-sided McNemar p < 0.05",
            "verdicts": ["ORACLE_MEMORY_USABLE", "ORACLE_MEMORY_PARTIAL", "ORACLE_MEMORY_NOT_USABLE"],
            "falsification": "plain arm oracle-2l-p0 not usable at the decisive budget -> backbone/"
                             "objective cannot exploit supplied memory (do not blame the gate)",
        },
        "frozen_ruler": {
            "tasks": "general_semantics_8k_dev_tasks.jsonl", "n_tasks": meta_ruler["n_tasks"],
            "tasks_sha256": meta_ruler["tasks_sha256"], "families": list(p8.FAMILIES),
            "primary_family": p8.PRIMARY_FAMILY,
            "harm": "any of cloze_open/cloze_mc/recall_near top-1 vs parent baseline of the same "
                    "budget with book-cluster 95% CI < 0 and Holm (m=3 per family) McNemar p < .05, "
                    "or lm_block BPB block-bootstrap 95% CI lower > 0",
        },
        "parent_baselines": {
            "fast": "runs/plastic_8k_2l/fast/evals/eval_<base>.json",
            "mid": "local/archived exploratory snapshot: _plastic_8k_2l_local/plastic_8k_2l/runs/"
                   "plastic_8k_2l/mid/evals/eval_<base>.json (or _archive/local_snapshots/*/"
                   "plastic_8k_2l/runs/plastic_8k_2l/mid/evals/eval_<base>.json)",
        },
        "seed": SEED,
        "mid_note": "mid is NOT pre-registered (exploratory isolated snapshot); no constant of the "
                    "pre-registered fast protocol changes for it",
    }
    CONFIG_MIRROR.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_MIRROR.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return cfg


def plan_cmd(args):
    n_plan = int(args.n_train) if getattr(args, "n_train", None) else N_TRAIN_EP_PLAN
    tmeta = build_train_plan(n_plan=n_plan, verbose=True)
    dmeta = build_dev_plan(verbose=True)
    if n_plan == N_TRAIN_EP_PLAN:
        write_config_mirror(tmeta, dmeta)
        print(f"[omc-plan] wrote {CONFIG_MIRROR}", flush=True)
    return tmeta, dmeta


# ================================================================== leakage audit
def leakage_cmd(args=None):
    """Full leakage audit (all 4 condition streams of every train-plan episode vs 29 dev books)."""
    ART.mkdir(parents=True, exist_ok=True)
    plan = load_train_plan()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    _, boundaries = p8.load_boundaries()
    bmap = {int(b["book_id"]): (int(b["tok_start"]), int(b["tok_end"])) for b in boundaries}
    sh = p8.heldout_shingles()
    n = int(args.max_episodes) if getattr(args, "max_episodes", None) else len(plan["L"])
    n = min(n, len(plan["L"]))
    per_cond = {c: np.zeros(n, dtype=np.int8) for c in CONDITIONS}
    boundary_viol = 0
    marker_bad = 0
    t0 = time.time()
    for i in range(n):
        off = int(plan["off"][i]); L = int(plan["L"][i])
        bid = int(plan["book"][i]); woff = int(plan["wrong_off"][i]); wbid = int(plan["wrong_book"][i])
        s, e = bmap[bid]
        ws, we = bmap[wbid]
        if not (off >= s and off + CTX_A_LEN + L <= e):
            boundary_viol += 1
        if not (woff >= ws and woff + L <= we) or wbid == bid:
            boundary_viol += 1
        T = np.asarray(mm[off + CTX_A_LEN: off + CTX_A_LEN + L], dtype=np.int64)
        W = np.asarray(mm[woff:woff + L], dtype=np.int64)
        if _has_marker(T) or _has_marker(W):
            marker_bad += 1
        perm = int(plan["perm"][i])
        if L >= 2 and np.array_equal(apply_perm(T, perm), T):
            boundary_viol += 1
        if L >= 2 and np.array_equal(W, T):
            boundary_viol += 1
        conds = _train_conditions_from(plan, i, mm)
        for cond in CONDITIONS:
            prompt, gold = conds[cond]
            x, _pos, _g = make_train_chunk(prompt, gold)
            per_cond[cond][i] = int(p8._has_hit(sh, p8.window_hashes(x.astype(np.uint64), p8.SHINGLE_K)))
        if (i + 1) % 5000 == 0:
            print(f"[omc-leak] {i + 1}/{n} ({time.time() - t0:.1f}s)", flush=True)

    prefixes = {}
    for name, lim in (("fast", N_FAST_EP), ("mid", N_TRAIN_EP_MID), ("probe", N_PROBE),
                      ("full_plan", N_TRAIN_EP_PLAN)):
        nn = min(n, lim)
        prefixes[name] = {
            "n_episodes": int(nn),
            "n_streams_checked": int(nn * len(CONDITIONS)),
            "n_streams_with_heldout_shingle": {c: int(per_cond[c][:nn].sum()) for c in CONDITIONS},
            "total_hits": int(sum(int(per_cond[c][:nn].sum()) for c in CONDITIONS)),
        }
    # dev plan checks (eval-only source; targets/wrong spans must contain no marker ids)
    dplan, dmeta = load_dev_plan()
    books = p8.load_heldout_books()
    names = dmeta["book_names"]
    dev_marker_bad = dev_len_bad = dev_wrong_same = 0
    for i in range(len(dplan["L"])):
        bi = int(dplan["book"][i]); wbi = int(dplan["wrong_book"][i])
        off = int(dplan["off"][i]); woff = int(dplan["wrong_off"][i]); L = int(dplan["L"][i])
        arr = books[names[bi]].astype(np.int64); warr = books[names[wbi]].astype(np.int64)
        T = arr[off + CTX_A_LEN: off + CTX_A_LEN + L]; W = warr[woff:woff + L]
        if _has_marker(T) or _has_marker(W):
            dev_marker_bad += 1
        if off < 0 or off + CTX_A_LEN + L > len(arr) or woff + L > len(warr):
            dev_len_bad += 1
        if wbi == bi or np.array_equal(W, T):
            dev_wrong_same += 1
        if L >= 2 and np.array_equal(apply_perm(T, int(dplan["perm"][i])), T):
            dev_wrong_same += 1
    leak = {
        "schema": "oracle_memory_ceiling_leakage_v1", "created_utc": now_utc(), "card": CARD,
        "shingle_k": p8.SHINGLE_K, "n_heldout_shingles": int(len(sh)),
        "heldout_books": sorted(int(k[2:]) for k in books),
        "prefixes": prefixes,
        "n_anchor_boundary_violations": int(boundary_viol),
        "n_marker_or_perm_violations": int(marker_bad),
        "dev_plan_checks": {"n_examples": int(len(dplan["L"])), "n_marker_violations": int(dev_marker_bad),
                            "n_bounds_violations": int(dev_len_bad),
                            "n_wrong_equal_or_same_book_violations": int(dev_wrong_same)},
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN),
        "train_plan_meta_sha256": sha_or_none(TRAIN_PLAN_META),
        "dev_plan_meta_sha256": sha_or_none(DEV_PLAN_META),
        "heldout_books_npz_sha256": sha_or_none(p8.DEV_BOOKS_NPZ),
        "elapsed_s": round(time.time() - t0, 1),
        "note": "all 4 condition streams of every train-plan episode checked against the union "
                "16-token shingle set of all 29 dev books; train source is train.bin only; dev "
                "books are eval-only; frozen v1/v2 suites untouched (v2 never opened)",
    }
    LEAKAGE_PATH.write_text(json.dumps(leak, indent=1), encoding="utf-8")
    bad = (boundary_viol or marker_bad or any(v["total_hits"] for v in prefixes.values())
           or dev_marker_bad or dev_len_bad or dev_wrong_same)
    print(f"[omc-leak] wrote {LEAKAGE_PATH} fast={prefixes['fast']['total_hits']} "
          f"mid={prefixes['mid']['total_hits']} boundary_viol={boundary_viol} "
          f"dev_bad={dev_marker_bad}/{dev_len_bad}/{dev_wrong_same} ({leak['elapsed_s']}s)",
          flush=True)
    if bad and n == len(plan["L"]):
        raise RuntimeError(f"leakage/hygiene audit failed: {leak}")
    return leak


# ==================================================================== model build
def base_arm_of(arm: str) -> str:
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown oracle arm {arm}")
    return ARM_SPECS[arm]["base"]


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    """Build the UNCHANGED parent 2L model of the arm's base architecture (same init stream)."""
    base = base_arm_of(arm)
    model, cfg = m2.build_model(base, tiny=tiny, seed=seed, device=device)
    cfg = dict(cfg)
    cfg["oracle_arm"] = arm
    cfg["base_arm"] = base
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    m = m2.TwoLLM(cfg)
    if device is not None:
        m = m.to(device)
    return m


# ============================================================ batched eval scoring
def _flags_for_eval_plug(plug):
    if plug is None:
        return None
    if plug == "randomwrite":
        return {"randomwrite": True, "rw_seed": p8.RW_BASE_SEED}
    return p8.flags_for_plug(plug)


@torch.inference_mode()
def score_examples(model, streams, device, plug=None, batch_size=32, use_amp=True):
    """Batched single-chunk scoring (fresh state per example) with StreamScorer.score_span math.

    streams: list of (x int64 (256,), positions list[int], gold list[int]).
    Returns rows with correct (span-exact top-1), first_token_top1, nll, n_tokens, nll_per_token.
    """
    amp = bool(use_amp) and device.type == "cuda"
    flags = _flags_for_eval_plug(plug)
    rows = []
    prev_mode = model.training
    model.eval()
    try:
        for i in range(0, len(streams), int(batch_size)):
            batch = streams[i:i + int(batch_size)]
            x = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits, _h, _st, _ls = model.forward_chunk(x, state=None, flags=flags)
            for bi, (bx, positions, gold) in enumerate(batch):
                sel = logits[bi, torch.tensor(positions, device=device)].float()
                lp = torch.log_softmax(sel, dim=-1)
                nll = 0.0
                am_list = []
                ok = []
                for k, g in enumerate(gold):
                    nll += -float(lp[k, int(g)])
                    am = int(lp[k].argmax())
                    am_list.append(am)
                    ok.append(int(am == int(g)))
                rows.append({"correct": int(all(ok)), "first_token_top1": int(ok[0]),
                             "nll": float(nll), "n_tokens": int(len(gold)),
                             "nll_per_token": float(nll / max(len(gold), 1)),
                             "pred_ids": am_list})
    finally:
        if prev_mode:
            model.train()
    return rows


def summarize_rows(rows, L_filter=None) -> dict:
    rs = [r for r in rows if (L_filter is None or int(r["n_tokens"]) in L_filter)]
    n = len(rs)
    corr = sum(int(r["correct"]) for r in rs)
    ft = sum(int(r["first_token_top1"]) for r in rs)
    nll = sum(float(r["nll"]) for r in rs)
    ntok = sum(int(r["n_tokens"]) for r in rs)
    return {"n": int(n), "correct": int(corr), "acc": round(corr / max(n, 1), 4),
            "first_token_top1": int(ft), "first_token_acc": round(ft / max(n, 1), 4),
            "n_tokens": int(ntok), "nll": round(nll, 5),
            "mean_nll_per_token": round(nll / max(ntok, 1), 5)}


# ================================================================ training step
def oracle_train_step(model, mm, win_row, plan, step, device, flags=None,
                      loss_ep_beta=LOSS_EP_BETA):
    """One optimisation step: 8 frozen NTP windows + 8 oracle-copy episodes (4096 tokens)."""
    # 1) NTP: exact parent NTP branch (8 independent 256-token windows)
    xs, ys = [], []
    for j in range(NTP_SLOTS):
        off = int(win_row[j][0])
        xs.append(np.asarray(mm[off:off + CTX], dtype=np.int64))
        ys.append(np.asarray(mm[off + 1:off + CTX + 1], dtype=np.int64))
    x = torch.from_numpy(np.stack(xs)).to(device)
    y = torch.from_numpy(np.stack(ys)).to(device)
    logits, _h, _st, lstats = model.forward_chunk(x, state=None, flags=flags)
    ce_ntp = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
    info = {"ce_ntp": float(ce_ntp.detach())}
    st_acc = {}
    for lk, st in lstats.items():
        p8._merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
    # 2) 8 oracle episodes (single 256-token chunks, fresh state; oracle condition only)
    x_row, pos_rows, gold_rows, Ls = [], [], [], []
    for slot in range(EP_SLOTS):
        idx = int(step) * EP_SLOTS + slot
        conds = _train_conditions_from(plan, idx, mm)
        prompt, gold = conds["oracle"]
        xk, pos, g = make_train_chunk(prompt, gold)
        x_row.append(xk); pos_rows.append(pos); gold_rows.append(g); Ls.append(len(g))
    xb = torch.from_numpy(np.stack(x_row)).to(device)
    logits_e, _h, _st, lstats_e = model.forward_chunk(xb, state=None, flags=flags)
    for lk, st in lstats_e.items():
        p8._merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
    sel = torch.stack([logits_e[k, p].float() for k in range(EP_SLOTS) for p in pos_rows[k]])
    gold_t = torch.tensor([g for gs in gold_rows for g in gs], dtype=torch.long, device=device)
    ce_ep = F.cross_entropy(sel, gold_t)
    info["ce_ep"] = float(ce_ep.detach())
    info["ce_oracle"] = float(ce_ep.detach())
    info["ep_n_scored"] = int(sum(Ls))
    info["ep_L_mean"] = round(float(np.mean(Ls)), 4)
    per_L = {}
    # per-L mean CE (detached; reporting only)
    k = 0
    for Lb in Ls:
        sub = sel[k:k + Lb].detach()
        gb = gold_t[k:k + Lb]
        per_L.setdefault(len(gb), []).append(float(F.cross_entropy(sub, gb)))
        k += Lb
    info["ce_by_L"] = {str(L): round(float(np.mean(v)), 5) for L, v in sorted(per_L.items())}
    loss = ce_ntp + float(loss_ep_beta) * ce_ep
    info["loss"] = float(loss.detach())
    info["stats"] = p8._mean_stats(st_acc)
    return loss, info


def probe_eval(model, mm, plan, indices, device, batch_size=32, use_amp=True):
    """Train-domain probe (never trained on): all 4 conditions on fixed probe episodes."""
    out = {}
    for cond in CONDITIONS:
        streams = []
        for i in indices:
            conds = _train_conditions_from(plan, int(i), mm)
            prompt, gold = conds[cond]
            x, pos, g = make_eval_stream(prompt, gold)
            streams.append((x, pos, g))
        rows = score_examples(model, streams, device, plug=None, batch_size=batch_size,
                              use_amp=use_amp)
        out[cond] = summarize_rows(rows)
        out[cond]["n_scored_tokens"] = int(sum(r["n_tokens"] for r in rows))
    return out


# ================================================================== mid snapshot
def ensure_mid_snapshot():
    """Isolated snapshot manifest + code copy for the exploratory (NOT pre-registered) mid run."""
    MID_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    mani = MID_SNAPSHOT_DIR / "snapshot_manifest.json"
    if mani.exists():
        return json.loads(mani.read_text(encoding="utf-8"))
    shutil.copyfile(Path(__file__).resolve(),
                    MID_SNAPSHOT_DIR / "code_snapshot_oracle_memory_ceiling.py")
    m = {
        "schema": "oracle_memory_ceiling_mid_snapshot_v1", "created_utc": now_utc(),
        "card": CARD, "label": EVIDENCE_LABEL[MID], "budget_spec": budget_spec(MID),
        "note": "exploratory mid-budget run (4,883 steps = 20,000,768 tokens), NOT pre-registered; "
                "isolated snapshot: code/protocol/config/plans hashed and code copied before "
                "training; the pre-registered fast protocol/constants are unchanged.",
        "module_sha256": sha_or_none(Path(__file__).resolve()),
        "protocol_sha256": sha_or_none(ROOT / PROTOCOL),
        "config_sha256": sha_or_none(CONFIG_MIRROR),
        "train_plan_npz_sha256": sha_or_none(TRAIN_PLAN_PATH),
        "train_plan_meta_sha256": sha_or_none(TRAIN_PLAN_META),
        "dev_plan_npz_sha256": sha_or_none(DEV_PLAN_PATH),
        "dev_plan_meta_sha256": sha_or_none(DEV_PLAN_META),
        "windows_json_sha256": sha_or_none(p8.WINDOWS_PATH),
        "frozen_ruler_sha256": sha_or_none(p8.DEV_TASKS),
    }
    mani.write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m


# ====================================================================== train cmd
def train_cmd(args):
    arm = args.arm
    base = base_arm_of(arm)
    budget = args.budget or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    if budget == MID:
        ensure_mid_snapshot()
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else train_dir(budget, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(SEED)
    plan = load_train_plan()
    win = p8.load_windows()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    model, cfg = build_model(arm, tiny=bool(args.tiny), seed=SEED, device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(BETA1, BETA2), weight_decay=WD)
    target_steps = int(args.max_steps) if getattr(args, "max_steps", None) else int(bspec["steps"])
    if int(target_steps) * EP_SLOTS > N_TRAIN_EP_MID:
        raise RuntimeError(f"target_steps {target_steps} exceeds train plan ({N_TRAIN_EP_MID} episodes)")
    warmup = int(min(bspec["warmup"], max(1, target_steps // 10))) if budget == FAST else int(bspec["warmup"])
    if getattr(args, "max_steps", None) and budget == MID and target_steps < int(bspec["steps"]):
        warmup = int(min(bspec["warmup"], max(1, target_steps // 10)))
    log_every = int(args.log_every if getattr(args, "log_every", None) is not None else bspec["log_every"])
    probe_every = int(args.probe_every if getattr(args, "probe_every", None) is not None else bspec["probe_every"])
    ckpt_every = int(bspec["ckpt_every"])
    probe_indices = list(range(N_PROBE_START, N_PROBE_START + N_PROBE))
    do_probe = not bool(getattr(args, "no_probe", False))
    state = {"arm": arm, "base_arm": base, "budget": budget, "step": 0, "target_steps": target_steps,
             "warmup": warmup, "completed": False, "history": [], "train_seconds": 0.0,
             "tokens_seen": 0, "seed": SEED, "tokens_per_step": TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "card": CARD, "layout_2l": cfg["layout_2l"], "from_scratch": True,
             "init": "seed_all(SEED) before plastic_8k_2l.build_model(base_arm) — identical "
                     "init stream to the parent 2L arm",
             "oracle_task": {"conditions": list(CONDITIONS), "loss": "CE_ntp + 1.0*CE_oracle_answer",
                             "ep_slots": EP_SLOTS, "ntp_slots": NTP_SLOTS,
                             "train_condition": "oracle"}}
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "train_log.jsonl"
    if getattr(args, "resume", False) and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        target_steps = int(state["target_steps"])
        warmup = int(state.get("warmup", warmup))
        print(f"[omc-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "base_arm": base, "budget": budget, "budget_spec": bspec, "config": cfg,
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": m2.analytic_param_breakdown(base),
        "flops_per_token": m2.flops_per_token(base),
        "seed": SEED, "steps": target_steps, "warmup": warmup, "tokens_per_step": TOKENS_PER_STEP,
        "tokens_total": target_steps * TOKENS_PER_STEP, "lr": LR, "lr_min": LR_MIN, "wd": WD,
        "loss_ep_beta": LOSS_EP_BETA, "from_scratch": True, "device": str(device),
        "task": {"markers": {"key": M_KEY, "query": M_QUERY, "ans": M_ANS, "pad": M_PAD},
                 "ctx_a_len": CTX_A_LEN, "target_lens": list(TARGET_LENS),
                 "conditions": list(CONDITIONS), "loss": "CE_ntp + 1.0*CE_oracle_answer"},
        "train_plan_meta_sha256": sha_or_none(TRAIN_PLAN_META),
        "dev_plan_meta_sha256": sha_or_none(DEV_PLAN_META),
        "windows_sha256": sha_or_none(p8.WINDOWS_PATH),
        "started": now_utc()}, indent=1), encoding="utf-8")
    print(f"[omc-train] arm={arm} base={base} budget={budget} layout={cfg['layout_2l']} "
          f"kind={cfg['plastic_kind']} params={model.num_params()} added={model.n_added_params()} "
          f"steps={target_steps} warmup={warmup} tokens/step={TOKENS_PER_STEP} device={device} "
          f"max_seconds={getattr(args, 'max_seconds', None)} tiny={bool(getattr(args, 'tiny', False))} "
          f"probe={do_probe}", flush=True)
    t0 = time.time()
    run_t0 = t0
    steps_data = win["steps_data"]
    while state["step"] < state["target_steps"]:
        if getattr(args, "max_seconds", None) and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        lr = m2.lr_at_step_2l(s, target_steps, warmup) if not getattr(args, "tiny", False) else LR
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = oracle_train_step(model, mm, steps_data[s % len(steps_data)], plan, s, device)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["loss"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        is_log = (state["step"] % log_every == 0 or state["step"] == 1
                  or state["step"] == state["target_steps"])
        is_probe = do_probe and (state["step"] == 1 or state["step"] % probe_every == 0
                                 or state["step"] == state["target_steps"])
        if is_log or is_probe:
            rec = {"step": int(state["step"]), "lr": round(lr, 8),
                   "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1),
                   "loss": info["loss"], "ce_ntp": info["ce_ntp"], "ce_ep": info["ce_ep"],
                   "ce_oracle": info.get("ce_oracle"), "ep_n_scored": info["ep_n_scored"],
                   "ce_by_L": info.get("ce_by_L"), "grad_norm": round(float(gn), 5),
                   "stats": info.get("stats", {})}
            if state["step"] % 100 == 0 or state["step"] == 1 or state["step"] == state["target_steps"]:
                rec["weight_norms"] = m2.param_norms(model)
            if is_log:
                print(f"[omc-train] {arm} step={state['step']}/{state['target_steps']} "
                      f"loss={info['loss']:.4f} ntp={info['ce_ntp']:.4f} ep={info['ce_ep']:.4f} "
                      f"lr={lr:.2e} ({rec['elapsed_s']}s)", flush=True)
            if is_probe:
                model.eval()
                pr = probe_eval(model, mm, plan, probe_indices, device)
                model.train()
                rec["type"] = "probe"
                rec["probe"] = pr
                print(f"[omc-probe] {arm} step={state['step']} "
                      f"acc oracle={pr['oracle']['acc']:.3f} wb={pr['wrong_book']['acc']:.3f} "
                      f"shuf={pr['shuffled']['acc']:.3f} none={pr['none']['acc']:.3f} "
                      f"ce oracle={pr['oracle']['mean_nll_per_token']:.3f} "
                      f"wb={pr['wrong_book']['mean_nll_per_token']:.3f} "
                      f"none={pr['none']['mean_nll_per_token']:.3f}", flush=True)
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[omc-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    probe_hist = [h for h in state["history"] if h.get("type") == "probe"]
    out = {
        "created_utc": now_utc(), "card": CARD, "arm": arm, "base_arm": base, "budget": budget,
        "budget_spec": bspec, "config": cfg, "completed": bool(state["completed"]),
        "step": int(state["step"]), "target_steps": int(state["target_steps"]),
        "warmup": int(warmup), "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "param_breakdown": m2.analytic_param_breakdown(base),
        "flops_per_token": m2.flops_per_token(base),
        "seed": SEED, "lr": LR, "lr_min": LR_MIN, "loss_ep_beta": LOSS_EP_BETA,
        "from_scratch": True, "history": state["history"],
        "probe_first": (probe_hist[0]["probe"] if probe_hist else None),
        "probe_last": (probe_hist[-1]["probe"] if probe_hist else None),
        "ckpt_sha256": sha_or_none(ckpt_path),
        "train_bin_sha256": sha_or_none(p8.TRAIN_BIN),
        "windows_sha256": sha_or_none(p8.WINDOWS_PATH),
        "train_plan_meta_sha256": sha_or_none(TRAIN_PLAN_META),
        "dev_plan_meta_sha256": sha_or_none(DEV_PLAN_META),
        "evidence_label": EVIDENCE_LABEL[budget], "pre_registered": bool(budget == FAST),
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[omc-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ======================================================================= eval cmd
def _dev_oracle_eval(model, device, batch_size=32, use_amp=True, plug=None):
    plan, meta = load_dev_plan()
    books = p8.load_heldout_books()
    names = meta["book_names"]
    conds_rows = {c: [] for c in CONDITIONS}
    t0 = time.time()
    # batched pass per condition
    for cond in CONDITIONS:
        streams = []
        meta_rows = []
        for i in range(len(plan["L"])):
            conds = _dev_conditions_from(plan, i, books, names)
            prompt, gold = conds[cond]
            x, pos, g = make_eval_stream(prompt, gold)
            streams.append((x, pos, g))
            L = int(plan["L"][i])
            book_name = names[int(plan["book"][i])]
            meta_rows.append({"id": f"om:{book_name}:{int(plan['off'][i])}:{L}", "book": book_name,
                              "L": L, "perm": int(plan["perm"][i])})
        rows = score_examples(model, streams, device, plug=plug, batch_size=batch_size,
                              use_amp=use_amp)
        for r, mrow in zip(rows, meta_rows):
            conds_rows[cond].append({**mrow, **r})
    out = {"created_utc": now_utc(), "n_examples": int(len(plan["L"])),
           "n_books": int(len(names)), "conditions": {}, "elapsed_s": round(time.time() - t0, 1)}
    for cond in CONDITIONS:
        rows = conds_rows[cond]
        summ = summarize_rows(rows)
        by_L = {str(L): summarize_rows(rows, L_filter={L}) for L in TARGET_LENS}
        if cond == "shuffled":
            summ["note"] = ("L=1 tasks have no non-identity permutation -> shuffled == oracle; "
                            "the shuffled comparison uses the L>=2 subset")
            summ["n_applicable_L_ge2"] = int(sum(1 for r in rows if r["L"] >= 2))
        out["conditions"][cond] = {"summary": summ, "by_L": {k: v for k, v in by_L.items()},
                                   "rows": rows}
    out["by_L"] = {str(L): {cond: summarize_rows(conds_rows[cond], L_filter={L})
                            for cond in CONDITIONS} for L in TARGET_LENS}
    return out


def eval_cmd(args):
    arm = args.arm
    base = base_arm_of(arm)
    budget = args.budget or DEFAULT_BUDGET
    plug = getattr(args, "plug", None)
    if plug is not None and (plug not in PLUGS or arm not in PLASTIC_ARMS):
        raise ValueError(f"plug {plug} not valid for arm {arm}")
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not getattr(args, "force", False):
        print(f"[omc-eval] exists, skipping {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ckpt_path = Path(args.ckpt) if getattr(args, "ckpt", None) else (train_dir(budget, arm) / "ckpt.pt")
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
    use_amp = not bool(getattr(args, "no_amp", False))
    t0 = time.time()
    out = {
        "schema": "oracle_memory_ceiling_eval_v1", "created_utc": now_utc(), "card": CARD,
        "arm": arm, "base_arm": base, "budget": budget, "plug": plug, "config": cfg,
        "layout_2l": cfg.get("layout_2l"), "plastic_kind": cfg.get("plastic_kind"),
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": m2.analytic_param_breakdown(base),
        "flops_per_token": m2.flops_per_token(base),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/") if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "plug_description": PLUG_DESCRIPTION.get(plug, "learned"),
        "device": str(device), "amp": use_amp and device.type == "cuda",
        "evidence_label": EVIDENCE_LABEL[budget], "pre_registered": bool(budget == FAST),
    }
    if not bool(getattr(args, "skip_oracle", False)):
        out["oracle_memory"] = _dev_oracle_eval(model, device, use_amp=use_amp, plug=plug)
        s = out["oracle_memory"]["conditions"]
        print(f"[omc-eval] {arm}{'@' + plug if plug else ''} [{budget}] oracle-memory dev "
              f"348: " + " ".join(f"{c}={s[c]['summary']['correct']}/{s[c]['summary']['n']}"
                                  f"(nll {s[c]['summary']['mean_nll_per_token']:.3f})"
                                  for c in CONDITIONS), flush=True)
    if not bool(getattr(args, "skip_ruler", False)):
        tasks, meta, by_fam, tsha = p8.load_dev_tasks()
        scorer = p8.StreamScorer(model, device, plug=plug, use_amp=use_amp)
        fams = {}
        for fam in p8.FAMILIES:
            fams[fam] = p8.eval_family(scorer, by_fam[fam], fam)
            print(f"[omc-eval] {arm}{'@' + plug if plug else ''} [{budget}] ruler {fam}: "
                  f"{fams[fam]['summary']} ({fams[fam]['elapsed_s']}s)", flush=True)
        out["ruler"] = {"families": fams, "tasks_sha256": tsha, "dev_meta_schema": meta["schema"]}
    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[omc-eval] wrote {out_path} ({out['elapsed_s']}s)", flush=True)
    return out


# ====================================================================== summarize
def _pair_top1_nll(rows_a, rows_b):
    pt = sc.paired_primary_test(rows_a, rows_b, field="correct", cluster_key="book",
                                n_boot=N_BOOT, seed=1234)
    ct = p8.cont_pair_test(rows_a, rows_b, field="nll_per_token", n_boot=N_BOOT, seed=1234)
    return pt, ct


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _gate_openness(gate):
    g = gate.get("gate_mean_tail") if gate else None
    if g is None:
        return None
    if g < GATE_OPEN_MIN:
        return "NOT_ENGAGED_GATES_CLOSED"
    if g > GATE_SAT_MAX:
        return "GATES_SATURATED_NO_SELECTIVITY"
    return "ENGAGED_GATES_OPEN"


def _arm_verdict(comp) -> str:
    p1 = comp["P1"]["cleared"]; p2 = comp["P2"]["cleared"]; p3 = comp["P3"]["cleared"]
    if p1 and p2 and p3:
        return "ORACLE_MEMORY_USABLE"
    if p1 or p3:
        return "ORACLE_MEMORY_PARTIAL"
    return "ORACLE_MEMORY_NOT_USABLE"


def summarize_cmd(args=None):
    budget = getattr(args, "budget", None) or DEFAULT_BUDGET
    bspec = budget_spec(budget)
    ed = evals_dir(budget)
    arms_evaluated = [a for a in ARMS if (ed / f"{eval_tag(a)}.json").exists()]
    if not arms_evaluated:
        raise FileNotFoundError(f"no eval files in {ed}")
    evs = {a: _read_json(ed / f"{eval_tag(a)}.json") for a in arms_evaluated}
    plug_evs = {}
    for a in arms_evaluated:
        for plug in PLUGS:
            p = ed / f"{eval_tag(a, plug)}.json"
            if p.exists():
                plug_evs[(a, plug)] = _read_json(p)
    meta = json.loads(p8.DEV_META.read_text(encoding="utf-8"))
    out_json, out_md = results_paths(budget)
    res = {"schema": "oracle_memory_ceiling_results_v1", "created_utc": now_utc(), "card": CARD,
           "parent_card": PARENT_CARD, "budget": budget, "budget_spec": bspec, "seed": SEED,
           "single_seed": True, "pre_registered": bool(budget == FAST),
           "evidence_label": EVIDENCE_LABEL[budget], "protocol": PROTOCOL,
           "dev_tasks_sha256": meta["tasks_sha256"], "dev_meta_schema": meta["schema"],
           "arms_evaluated": arms_evaluated,
           "task_format": {"markers": {"key": M_KEY, "query": M_QUERY, "ans": M_ANS, "pad": M_PAD},
                           "ctx_a_len": CTX_A_LEN, "target_lens": list(TARGET_LENS),
                           "template": "A [KEY] slot [QUERY] A [ANS] -> T",
                           "conditions": list(CONDITIONS),
                           "loss": "CE_ntp + 1.0*CE_oracle_answer"},
           "primary": {"endpoint": "span-exact top-1", "holm_m": HOLM_M, "n_boot": N_BOOT,
                       "comparisons": [{"id": cid, "diff": f"{a} - {b}", "task_set": ts}
                                       for cid, a, b, ts in COMPARISONS],
                       "cleared": "diff_pp>0 AND book-cluster CI lower>0 AND task CI lower>0 AND "
                                  "Holm McNemar p<0.05"},
           "arms": {}}

    for arm in arms_evaluated:
        ev = evs[arm]
        tr_path = train_dir(budget, arm) / "train.json"
        tr = _read_json(tr_path) if tr_path.exists() else None
        om = ev.get("oracle_memory")
        rec = {"base_arm": ARM_SPECS[arm]["base"], "layout": ARM_SPECS[arm]["layout"],
               "kind": ARM_SPECS[arm]["kind"], "params": ev.get("params"),
               "added_params": ev.get("added_params"),
               "param_breakdown": m2.analytic_param_breakdown(ARM_SPECS[arm]["base"]),
               "flops_per_token": m2.flops_per_token(ARM_SPECS[arm]["base"])["total"],
               "checkpoint_sha256": ev.get("checkpoint_sha256"), "train_step": ev.get("train_step"),
               "train": ({"completed": tr.get("completed"), "step": tr.get("step"),
                          "target_steps": tr.get("target_steps"), "tokens_seen": tr.get("tokens_seen"),
                          "train_seconds": tr.get("train_seconds"), "tok_per_s": tr.get("tok_per_s"),
                          "probe_first": tr.get("probe_first"), "probe_last": tr.get("probe_last")}
                         if tr else None)}
        if om is not None:
            rec["conditions"] = {c: om["conditions"][c]["summary"] for c in CONDITIONS}
            rec["by_L"] = {str(L): {c: om["by_L"][str(L)][c] for c in CONDITIONS}
                           for L in TARGET_LENS}
            comp = {}
            raw_ps = []
            for cid, a_cond, b_cond, ts in COMPARISONS:
                ra = om["conditions"][a_cond]["rows"]
                rb = om["conditions"][b_cond]["rows"]
                if ts == "L>=2":
                    ra = [r for r in ra if int(r["n_tokens"]) >= 2]
                    rb = [r for r in rb if int(r["n_tokens"]) >= 2]
                elif ts != "all":
                    raise ValueError(ts)
                pt, ct = _pair_top1_nll(ra, rb)
                comp[cid] = {"comparison": f"{a_cond} - {b_cond}", "task_set": ts,
                             "n_tasks": int(pt.get("n", 0)), "top1": pt, "nll": ct}
                raw_ps.append(pt.get("mcnemar_exact_p", 1.0))
            adjs = sc.holm(raw_ps)
            for (cid, _a, _b, _ts), p_adj in zip(COMPARISONS, adjs):
                r = comp[cid]
                pt = r["top1"]
                ci_cl = pt["cluster_bootstrap_pooled_ci_pp"]
                ci_task = pt["task_bootstrap_ci_pp"]
                improved = pt["diff_pp"] > 0
                ci_cl_excl = bool((ci_cl[0] > 0) if improved else (ci_cl[1] < 0))
                ci_task_excl = bool((ci_task[0] > 0) if improved else (ci_task[1] < 0))
                r["holm_adjusted_p"] = round(float(p_adj), 6)
                r["ci_cluster_excludes_zero"] = ci_cl_excl
                r["ci_task_excludes_zero"] = ci_task_excl
                r["cleared"] = bool(improved and ci_cl_excl and ci_task_excl and p_adj < 0.05)
                r["direction"] = "gain" if improved else ("loss" if pt["diff_pp"] < 0 else "tie")
            rec["primary_comparisons"] = {"by_id": comp, "holm_m": HOLM_M,
                                          "verdict": _arm_verdict(comp)}
        # ruler no-harm vs parent baseline (same base arm, same budget)
        if ev.get("ruler"):
            base = ARM_SPECS[arm]["base"]
            par, par_path = parent_baseline_eval(base, budget)
            rul = {"families": {fam: ev["ruler"]["families"][fam]["summary"] for fam in p8.FAMILIES},
                   "tasks_sha256": ev["ruler"].get("tasks_sha256"),
                   "parent_baseline_path": str(par_path),
                   "parent_baseline_found": bool(par is not None)}
            if par is not None:
                harm_ps = []
                harm_fams = []
                vs_parent = {}
                for fam in ("cloze_open", "cloze_mc", "recall_near"):
                    ra = ev["ruler"]["families"][fam]["rows"]
                    rb = par["families"][fam]["rows"]
                    pt, ct = _pair_top1_nll(ra, rb)
                    vs_parent[fam] = {"top1": pt, "nll": ct}
                    harm_ps.append(pt.get("mcnemar_exact_p", 1.0))
                    harm_fams.append(fam)
                adjs = sc.holm(harm_ps)
                for fam, pa in zip(harm_fams, adjs):
                    r = vs_parent[fam]
                    ci = r["top1"]["cluster_bootstrap_pooled_ci_pp"]
                    r["holm_mcnemar_p"] = round(float(pa), 6)
                    r["harm"] = bool(r["top1"]["diff_pp"] < 0 and ci[1] < 0 and pa < 0.05)
                    r["gain"] = bool(r["top1"]["diff_pp"] > 0 and ci[0] > 0 and pa < 0.05)
                ra = ev["ruler"]["families"]["lm_block"]["rows"]
                rb = par["families"]["lm_block"]["rows"]
                lb = p8.cont_pair_test(ra, rb, field="bpb", n_boot=N_BOOT)
                vs_parent["lm_block"] = {"bpb_diff_mean_block": lb["mean_diff"],
                                         "ci_block_bootstrap": lb["cluster_bootstrap_ci"],
                                         "n_blocks": lb["n"],
                                         "harm": bool(lb["cluster_bootstrap_ci"][0] > 0),
                                         "gain": bool(lb["cluster_bootstrap_ci"][1] < 0)}
                harm_list = [f for f in ("cloze_open", "cloze_mc", "recall_near")
                             if vs_parent[f]["harm"]] + (["lm_block"] if vs_parent["lm_block"]["harm"] else [])
                rul["vs_parent_baseline"] = vs_parent
                rul["harm_families"] = harm_list
                rul["no_harm"] = bool(not harm_list)
            rec["ruler_v1"] = rul
        # gate / plug diagnostics for plastic arms
        if ARM_SPECS[arm]["kind"] != "none":
            gate = m2._gate_summary(tr) if tr else None
            gd = {"gate_mean_tail": (gate or {}).get("gate_mean_tail"),
                  "gate_mean_last": (gate or {}).get("gate_mean_last"),
                  "gate_slow_mean_tail": (gate or {}).get("gate_slow_mean_tail"),
                  "sf_norm_tail": (gate or {}).get("sf_norm_tail"),
                  "ss_norm_tail": (gate or {}).get("ss_norm_tail"),
                  "out_rms_tail": (gate or {}).get("out_rms_tail"),
                  "openness_thresholds": {"open_min": GATE_OPEN_MIN, "saturated_max": GATE_SAT_MAX},
                  "openness_class": _gate_openness(gate),
                  "plugs": {}}
            for plug in PLUGS:
                pev = plug_evs.get((arm, plug))
                if pev is None or pev.get("oracle_memory") is None or om is None:
                    continue
                p_om = pev["oracle_memory"]
                pl = {"oracle_summary": p_om["conditions"]["oracle"]["summary"],
                      "conditions_summary": {c: p_om["conditions"][c]["summary"] for c in CONDITIONS}}
                ra = om["conditions"]["oracle"]["rows"]
                pb = p_om["conditions"]["oracle"]["rows"]
                pt, ct = _pair_top1_nll(ra, pb)      # learned - plug (positive = learned better)
                pl["oracle_learned_vs_plug"] = {"top1": pt, "nll": ct}
                gd["plugs"][plug] = pl
            rec["gate_diagnostics"] = gd
        res["arms"][arm] = rec

    # ---- falsification reading
    p0 = res["arms"].get("oracle-2l-p0")
    p1 = res["arms"].get("oracle-2l-p1")
    if p0 is None or p0.get("primary_comparisons") is None:
        reading = "PLAIN_ARM_NOT_EVALUATED"
    elif p0["primary_comparisons"]["verdict"] == "ORACLE_MEMORY_USABLE":
        reading = "PLAIN_ARM_EXPLOITS_SUPPLIED_MEMORY_BACKBONE_OK_DELIVERY_SELECTIVITY_IS_THE_BOTTLENECK"
    elif p0["primary_comparisons"]["verdict"] == "ORACLE_MEMORY_PARTIAL":
        reading = "PLAIN_ARM_PARTIAL_COPY_ONLY_NOT_A_CLEAN_PASS"
    else:
        reading = "PLAIN_ARM_CANNOT_EXPLOIT_SUPPLIED_MEMORY_AT_THIS_BUDGET"
    any_signal = any((res["arms"][a].get("primary_comparisons") or {}).get("verdict")
                     in ("ORACLE_MEMORY_USABLE", "ORACLE_MEMORY_PARTIAL") for a in arms_evaluated)
    if budget == FAST:
        verdict = "FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE"
        directional = ("SUGGESTIVE_ORACLE_SIGNAL_NEEDS_MID_OR_FULL" if any_signal
                       else "FAST_UNDERPOWERED_NO_SIGNAL")
    else:
        verdict = "EXPLORATORY_MID_NOT_PREREGISTERED"
        directional = "EXPLORATORY_ONLY"
    res["falsification"] = {
        "e1_reading": reading,
        "plain_arm_verdict": (p0["primary_comparisons"]["verdict"]
                              if p0 and p0.get("primary_comparisons") else None),
        "bio_arm_verdict": (p1["primary_comparisons"]["verdict"]
                            if p1 and p1.get("primary_comparisons") else None),
        "verdict": verdict, "directional_reading": directional,
        "any_arm_signal": bool(any_signal),
        "note": ("fast is a 1.23M-token smoke (NOT semantic evidence); the falsification reading "
                 "is decisive only at the exploratory mid budget or a full run. If the plain arm "
                 "cannot exploit the supplied span, do not blame the gate."),
    }
    # leakage summary if available
    if LEAKAGE_PATH.exists():
        lk = _read_json(LEAKAGE_PATH)
        res["leakage"] = {"path": str(LEAKAGE_PATH), "prefixes": lk.get("prefixes"),
                          "n_anchor_boundary_violations": lk.get("n_anchor_boundary_violations"),
                          "dev_plan_checks": lk.get("dev_plan_checks")}
    res["timing"] = {
        "train_seconds": {a: (res["arms"][a]["train"] or {}).get("train_seconds") for a in arms_evaluated},
        "eval_seconds": {a: evs[a].get("elapsed_s") for a in arms_evaluated},
        "plug_eval_seconds": {f"{a}@{p}": ev.get("elapsed_s") for (a, p), ev in plug_evs.items()},
    }
    out_json.write_text(json.dumps(res, indent=1), encoding="utf-8")
    out_md.write_text(render_results_md(res), encoding="utf-8")
    print(f"[omc-sum] budget={budget} verdict={verdict} reading={reading} "
          f"arms={arms_evaluated} wrote {out_json.name}", flush=True)
    return res


def render_results_md(res) -> str:
    L = []
    L.append(f"# E1 oracle-memory ceiling — budget `{res['budget']}` (card {CARD})\n")
    L.append(f"_created {res['created_utc']} · single seed {res['seed']} · 8k development ruler v1 "
             f"({res.get('dev_meta_schema', 'n/a')}, tasks sha `{(res.get('dev_tasks_sha256') or '')[:16]}`) — "
             f"NOT the frozen 16k suite_\n")
    L.append(f"**Evidence class:** {res['evidence_label']}\n")
    f = res["falsification"]
    L.append("## Verdict\n")
    L.append(f"- budget verdict: **{f['verdict']}** (directional: `{f['directional_reading']}`)")
    L.append(f"- E1 reading: **{f['e1_reading']}**")
    L.append(f"- plain arm `oracle-2l-p0`: `{f['plain_arm_verdict']}`; "
             f"bio arm `oracle-2l-p1`: `{f['bio_arm_verdict']}`")
    L.append(f"- {f['note']}\n")
    L.append("## Task format (pre-registered)\n")
    tf = res["task_format"]
    L.append(f"- markers: KEY={tf['markers']['key']}, QUERY={tf['markers']['query']}, "
             f"ANS={tf['markers']['ans']}, PAD={tf['markers']['pad']} (single ids absent from "
             f"train.bin and the 29 dev books); ctx A {tf['ctx_a_len']} tokens; L in {tf['target_lens']}")
    L.append(f"- template: `{tf['template']}`; prompt len 243+L; example len 243+2L <= 249 <= 256")
    L.append(f"- conditions: {tf['conditions']}; loss `{tf['loss']}`\n")
    L.append("## Four-condition dev table (held-out 348 examples = 29 books x 12)\n")
    L.append("| arm | condition | correct/n | span-exact top-1 | first-token top-1 | NLL/token |")
    L.append("|---|---|---|---|---|---|")
    for arm in res["arms_evaluated"]:
        a = res["arms"][arm]
        if "conditions" not in a:
            continue
        for c in CONDITIONS:
            s = a["conditions"][c]
            L.append(f"| {arm} | {c} | {s['correct']}/{s['n']} | {s['acc']*100:.1f}% | "
                     f"{s['first_token_acc']*100:.1f}% | {s['mean_nll_per_token']:.4f} |")
    L.append("\n## By-length breakdown (span-exact top-1)\n")
    L.append("| arm | L | n | oracle | wrong_book | shuffled | none | oracle NLL/tok |")
    L.append("|---|---|---|---|---|---|---|---|")
    for arm in res["arms_evaluated"]:
        a = res["arms"][arm]
        if "by_L" not in a:
            continue
        for lk in ("1", "2", "3"):
            b = a["by_L"][lk]
            n = b["oracle"]["n"]
            L.append(f"| {arm} | {lk} | {n} | {b['oracle']['correct']}/{n} ({b['oracle']['acc']*100:.1f}%) | "
                     f"{b['wrong_book']['correct']}/{n} | {b['shuffled']['correct']}/{n} | "
                     f"{b['none']['correct']}/{n} | {b['oracle']['mean_nll_per_token']:.4f} |")
    L.append("\n## Primary mechanism check (span-exact top-1; Holm m=3 per arm)\n")
    L.append("| arm | comp | task set | n | oracle | control | diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | cleared | NLL diff | NLL cluster CI |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in res["arms_evaluated"]:
        a = res["arms"][arm]
        pc = a.get("primary_comparisons")
        if not pc:
            continue
        for cid, _x, _y, _ts in COMPARISONS:
            r = pc["by_id"][cid]
            pt, nt = r["top1"], r["nll"]
            L.append(f"| {arm} | {cid} {r['comparison']} | {r['task_set']} | {r['n_tasks']} | "
                     f"{pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | {pt['diff_pp']:+.2f} | "
                     f"{pt['cluster_bootstrap_pooled_ci_pp']} | {pt['task_bootstrap_ci_pp']} | "
                     f"{pt['mcnemar_exact_p']:.4g} | {r['holm_adjusted_p']:.4g} | "
                     f"**{r['cleared']}** | {nt['mean_diff']:+.4f} | {nt['cluster_bootstrap_ci']} |")
        L.append(f"- `{arm}` verdict: **{pc['verdict']}**")
    L.append("\n## Training curves (train-domain probe, 64 episodes, never trained on)\n")
    L.append("| arm | probe | oracle acc | wrong_book acc | shuffled acc | none acc | oracle CE/tok | wrong_book CE/tok | shuffled CE/tok | none CE/tok |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for arm in res["arms_evaluated"]:
        tr = res["arms"][arm].get("train")
        if not tr:
            continue
        for tag in ("probe_first", "probe_last"):
            pr = tr.get(tag)
            if not pr:
                continue
            L.append(f"| {arm} | {tag} | {pr['oracle']['acc']*100:.1f}% | {pr['wrong_book']['acc']*100:.1f}% | "
                     f"{pr['shuffled']['acc']*100:.1f}% | {pr['none']['acc']*100:.1f}% | "
                     f"{pr['oracle']['mean_nll_per_token']:.4f} | {pr['wrong_book']['mean_nll_per_token']:.4f} | "
                     f"{pr['shuffled']['mean_nll_per_token']:.4f} | {pr['none']['mean_nll_per_token']:.4f} |")
    L.append("\n## Frozen 8k dev ruler v1 (no-harm / regression check vs parent baseline, same budget)\n")
    L.append("| arm | cloze_open | cloze_mc | recall_far | recall_near | lm_block BPB | no_harm | harm families |")
    L.append("|---|---|---|---|---|---|---|---|")
    for arm in res["arms_evaluated"]:
        r = res["arms"][arm].get("ruler_v1")
        if not r:
            continue
        fams = r["families"]
        L.append(f"| {arm} | {fams['cloze_open']['correct']}/{fams['cloze_open']['n']} | "
                 f"{fams['cloze_mc']['correct']}/{fams['cloze_mc']['n']} | "
                 f"{fams['recall_far']['correct']}/{fams['recall_far']['n']} | "
                 f"{fams['recall_near']['correct']}/{fams['recall_near']['n']} | "
                 f"{fams['lm_block']['bpb']:.4f} | {r.get('no_harm')} | {r.get('harm_families')} |")
    L.append("\n| arm | family | arm | parent | diff pp | cluster CI pp | Holm p | harm |")
    L.append("|---|---|---|---|---|---|---|---|")
    for arm in res["arms_evaluated"]:
        r = res["arms"][arm].get("ruler_v1")
        if not r or "vs_parent_baseline" not in r:
            continue
        vp = r["vs_parent_baseline"]
        for fam in ("cloze_open", "cloze_mc", "recall_near"):
            pt = vp[fam]["top1"]
            L.append(f"| {arm} | {fam} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | "
                     f"{pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{vp[fam].get('holm_mcnemar_p')} | {vp[fam]['harm']} |")
        lb = vp["lm_block"]
        L.append(f"| {arm} | lm_block BPB | — | — | {lb['bpb_diff_mean_block']:+.4f} | "
                 f"{lb['ci_block_bootstrap']} | — | {lb['harm']} |")
    L.append("\n## Gate / plug-in diagnostics (plastic arms; diagnostic only, not part of the primary bar)\n")
    L.append("| arm | gate_mean_tail | gate_slow_tail | sf_norm_tail | ss_norm_tail | out_rms_tail | openness |")
    L.append("|---|---|---|---|---|---|---|")
    for arm in res["arms_evaluated"]:
        gd = res["arms"][arm].get("gate_diagnostics")
        if not gd:
            continue
        L.append(f"| {arm} | {gd.get('gate_mean_tail')} | {gd.get('gate_slow_mean_tail')} | "
                 f"{gd.get('sf_norm_tail')} | {gd.get('ss_norm_tail')} | {gd.get('out_rms_tail')} | "
                 f"**{gd.get('openness_class')}** |")
    L.append("\n| arm@plug | oracle top-1 (learned) | oracle top-1 (plug) | learned−plug pp | cluster CI pp | McNemar p | NLL diff | NLL cluster CI |")
    L.append("|---|---|---|---|---|---|---|---|")
    for arm in res["arms_evaluated"]:
        gd = res["arms"][arm].get("gate_diagnostics")
        if not gd:
            continue
        for plug, pl in gd.get("plugs", {}).items():
            pt = pl["oracle_learned_vs_plug"]["top1"]
            nt = pl["oracle_learned_vs_plug"]["nll"]
            L.append(f"| {arm}@{plug} | {pt['a_acc']*100:.1f}% | {pt['b_acc']*100:.1f}% | "
                     f"{pt['diff_pp']:+.2f} | {pt['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{pt['mcnemar_exact_p']:.4g} | {nt['mean_diff']:+.4f} | {nt['cluster_bootstrap_ci']} |")
    if res.get("leakage"):
        lk = res["leakage"]
        L.append("\n## Leakage audit (16-token shingles vs 29 dev books)\n")
        for name, v in lk.get("prefixes", {}).items():
            L.append(f"- {name}: {v['n_streams_checked']} streams, hits {v['n_streams_with_heldout_shingle']} "
                     f"(total {v['total_hits']})")
        L.append(f"- boundary violations: {lk.get('n_anchor_boundary_violations')}; dev plan checks: {lk.get('dev_plan_checks')}")
    L.append("\n## Cost / timing\n")
    tm = res.get("timing", {})
    L.append(f"- train seconds: {tm.get('train_seconds')}")
    L.append(f"- eval seconds: {tm.get('eval_seconds')}")
    L.append(f"- plug eval seconds: {tm.get('plug_eval_seconds')}")
    L.append("\nHonest negative accepted; see `oracle_memory_ceiling_protocol.md` for the pre-registered "
             "task, plans, bars and caveats. Exact-copy ceiling — not a semantic claim.\n")
    return "\n".join(L) + "\n"


# ==================================================================== smoke/sanity/layout
def smoke_cmd(args):
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    plan = load_train_plan()
    win = p8.load_windows()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    device = p8.device_of(args.device)
    arms = (args.arm,) if getattr(args, "arm", None) else ARMS
    out = {}
    for arm in arms:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=False, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(BETA1, BETA2), weight_decay=WD)
        peak_mb = 0.0
        step_times = []
        losses = []
        info = {}
        for s in range(int(args.steps)):
            ts = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, info = oracle_train_step(model, mm, win["steps_data"][s], plan, s, device)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            if device.type == "cuda":
                peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 1e6)
            step_times.append(time.time() - ts)
            losses.append(float(info["loss"]))
            if not math.isfinite(float(info["loss"])):
                raise RuntimeError(f"non-finite loss in smoke {arm}")
        steady = float(np.median(step_times[1:])) if len(step_times) > 1 else float(step_times[0])
        rec = {"schema": "oracle_memory_ceiling_smoke_v1", "created_utc": now_utc(), "card": CARD,
               "arm": arm, "base_arm": ARM_SPECS[arm]["base"], "config": cfg,
               "params": model.num_params(), "added_params": model.n_added_params(),
               "device": str(device),
               "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               "steps": int(args.steps), "losses": [round(x, 5) for x in losses],
               "step_seconds": [round(x, 4) for x in step_times],
               "steady_step_s": round(steady, 4),
               "tokens_per_s": round(TOKENS_PER_STEP / steady, 1),
               "estimated_fast_train_s": round(steady * N_FAST_STEPS, 1),
               "estimated_mid_train_s": round(steady * N_MID_STEPS, 1),
               "peak_vram_mb": round(peak_mb, 1), "elapsed_s": round(time.time() - t0, 2),
               "first_step_stats": info.get("stats", {}), "tokens_per_step": TOKENS_PER_STEP}
        (SMOKE_DIR / f"smoke_{arm}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        out[arm] = rec
        print(f"[omc-smoke] {arm} params={rec['params']} losses={rec['losses']} "
              f"step_s={rec['step_seconds']} steady={rec['steady_step_s']}s "
              f"peak_vram={rec['peak_vram_mb']}MB est_fast={rec['estimated_fast_train_s']}s "
              f"est_mid={rec['estimated_mid_train_s']}s ({rec['elapsed_s']}s)", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def sanity_cmd(args):
    """Tiny 2-layer sanity: loss decreases on overfit oracle episodes + gate grad flow."""
    ART.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    plan = load_train_plan()
    mm = np.memmap(p8.TRAIN_BIN, dtype=np.uint16, mode="r")
    # 8 fixed oracle episodes (train plan indices 0..7) as 256-token chunks
    x_row, pos_rows, gold_rows = [], [], []
    for i in range(8):
        conds = _train_conditions_from(plan, i, mm)
        prompt, gold = conds["oracle"]
        xk, pos, g = make_train_chunk(prompt, gold)
        x_row.append(xk); pos_rows.append(pos); gold_rows.append(g)
    xb = torch.from_numpy(np.stack(x_row)).to(device)
    gold_t = torch.tensor([g for gs in gold_rows for g in gs], dtype=torch.long, device=device)
    out = {}
    arms = (args.arm,) if getattr(args, "arm", None) else ARMS
    for arm in arms:
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(BETA1, BETA2), weight_decay=0.0)
        losses = []
        gate_grads = {}
        lstats = {}
        for step in range(int(args.steps)):
            opt.zero_grad(set_to_none=True)
            logits, _h, _st, lstats = model.forward_chunk(xb, state=None)
            sel = torch.stack([logits[k, p].float() for k in range(8) for p in pos_rows[k]])
            loss = F.cross_entropy(sel, gold_t)
            loss.backward()
            if step == 0:
                for name, prm in model.named_parameters():
                    if prm.grad is not None and any(k in name for k in ("gate_a", "gate_b", "lam_logit", "step_logit")):
                        gate_grads[name] = float(prm.grad.abs().max())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        rec = {"schema": "oracle_memory_ceiling_sanity_v1", "created_utc": now_utc(), "card": CARD,
               "arm": arm, "tiny_cfg": cfg, "params": model.num_params(),
               "added_params": model.n_added_params(), "steps": int(args.steps),
               "loss_start": round(losses[0], 5), "loss_end": round(losses[-1], 5),
               "loss_min": round(min(losses), 5), "decreased": bool(losses[-1] < losses[0]),
               "gate_grads_step0": gate_grads, "final_stats": lstats, "device": str(device)}
        if ARM_SPECS[arm]["kind"] != "none":
            if not gate_grads or any(v <= 0 for v in gate_grads.values()):
                raise RuntimeError(f"missing/zero gate gradient for {arm}: {gate_grads}")
        if not rec["decreased"]:
            raise RuntimeError(f"tiny sanity loss did not decrease for {arm}: {losses[0]} -> {losses[-1]}")
        out[arm] = rec
        print(f"[omc-sanity] {arm} loss {rec['loss_start']} -> {rec['loss_end']} "
              f"gate_grads={ {k: round(v, 6) for k, v in gate_grads.items()} }", flush=True)
        del model, opt
    (ART / "sanity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def layout_cmd():
    rows = []
    for arm in ARMS:
        base = ARM_SPECS[arm]["base"]
        pb = m2.analytic_param_breakdown(base)
        fl = m2.flops_per_token(base)
        rows.append({"oracle_arm": arm, "base_arm": base, "layout": ARM_SPECS[arm]["layout"],
                     "kind": ARM_SPECS[arm]["kind"], "d_ff": ARM_SPECS[arm]["d_ff"],
                     "params": pb["total"], "added": pb["plastic"],
                     "flops_total": fl["total"], "flops_plastic_read": fl["plastic_read"]})
    fmt = {"markers": {"key": M_KEY, "query": M_QUERY, "ans": M_ANS, "pad": M_PAD},
           "ctx_a_len": CTX_A_LEN, "target_lens": list(TARGET_LENS),
           "prompt_len_formula": "243 + L", "example_len_formula": "243 + 2L",
           "tokens_per_step": TOKENS_PER_STEP, "ntp_slots": NTP_SLOTS, "ep_slots": EP_SLOTS,
           "n_train_ep_plan": N_TRAIN_EP_PLAN, "n_train_ep_mid": N_TRAIN_EP_MID,
           "n_fast_ep": N_FAST_EP, "n_probe": N_PROBE, "n_dev_examples": N_DEV_EXAMPLES,
           "n_dev_shuffled_subset": int(sum(1 for L in DEV_L_PER_BOOK if L >= 2) * N_DEV_BOOKS),
           "budgets": {b: budget_spec(b) for b in BUDGET_ORDER}}
    return {"arms": rows, "format": fmt}


# ==================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description="E1 oracle-memory ceiling (2L/8k)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--n-train", type=int, default=None)
    p = sub.add_parser("leakage")
    p.add_argument("--max-episodes", type=int, default=None)
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=BUDGET_ORDER)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--probe-every", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--no-probe", action="store_true")
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=BUDGET_ORDER)
    p.add_argument("--plug", default=None)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--skip-oracle", action="store_true")
    p.add_argument("--skip-ruler", action="store_true")
    p.add_argument("--device", default=None)
    p = sub.add_parser("summarize")
    p.add_argument("--budget", default=DEFAULT_BUDGET, choices=BUDGET_ORDER)
    p = sub.add_parser("smoke")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--arm", default=None, choices=ARMS)
    p.add_argument("--device", default=None)
    p = sub.add_parser("sanity")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--arm", default=None, choices=ARMS)
    p.add_argument("--device", default=None)
    sub.add_parser("layout")
    args = ap.parse_args()
    if args.cmd == "plan":
        plan_cmd(args)
    elif args.cmd == "leakage":
        leakage_cmd(args)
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
    elif args.cmd == "layout":
        print(json.dumps(layout_cmd(), indent=1))


if __name__ == "__main__":
    main()
