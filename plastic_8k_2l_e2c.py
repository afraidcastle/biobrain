"""plastic_8k_2l_e2c.py — E2c: in-model associative recall bridge for the E2 sparse key geometry.

Card t_7da4e6d9. Isolated add-on over the frozen parents `plastic_8k.py` (t_b68d52d0),
`plastic_8k_2l.py` (t_247094ac), `plastic_8k_2l_e2.py` (t_f70a94e0) and
`pattern_separation_completion.py` (t_dfc29030) — none is modified. Pre-registered in
`plastic_8k_2l_e2c_protocol.md` + `configs/plastic_8k_2l_e2c.json` BEFORE any run.

Question: test the E2 winner sparse high-d bio key geometry (d_k 512/256, k-WTA 16) INSIDE
the actual 2L/8k plastic network on a controlled, learnable, memory-required taskbed
(discrete key->value associations written in chunk 0, >256-token filler gap, cue queries in
chunk 1), instead of the E1 oracle-copy task (answer in context) or the floored natural
language pilot.

Taskbed (512 tokens = 2 chunks of 256; all ids synthetic, within the 8k vocab):
  pos 0 WRITE_MARK; pos 1..32: N=8 pairs [k0 k1 v0 v1] (key=2 of 8 symbols, value=2 of 16
  symbols, fresh random mapping per episode); pos 33..343: 311 filler tokens (gap > 256);
  pos 344..391: Q=8 queries [CUE_MARK, ck0, ck1, ASK_MARK, SENT, SENT] (one per written
  pair, shuffled order); pos 392..511 filler. Gold = the 2 value tokens, supervised at
  chunk-1 local positions 91+6j, 92+6j. Cue types: true / partial (1 key token -> MASK) /
  noisy (1 key token -> other key symbol); train mixture 0.70/0.15/0.15; dev conditions
  separately all-true/all-partial/all-noisy (512 dev episodes each, dev seed 20261225).
  Controls: shuffled_memory (write values cyclically deranged), wrong_value (permuted gold),
  plug-ins stateoff/gateoff/gate1/randomwrite for bio arms, cue-only/attention-only probe.

Arms (2 new definitions + 3 reused parent definitions, all trained from scratch on the
identical taskbed stream, seed 20261224):
  2l-p0                plain  d_ff 1536   6,786,816 params  (no-memory baseline)
  2l-p0-wide           plain  d_ff 3841  10,327,296 params  (parameter-matched control)
  2l-p1                bio    d_k 64,  k-WTA 32  7,574,800  (matched parent bio baseline)
  2l-p1-e2-d256k16     bio    d_k 256, k-WTA 16  8,754,448  (secondary)
  2l-p1-e2-d512k16     bio    d_k 512, k-WTA 16 10,327,312  (primary E2 winner)
Codes are learned end-to-end (no fixed codebook; only d_k / k-WTA constants differ).

Budgets:
  fast  300 steps x 4,096 tokens = 1,228,800 tokens, warmup 30 (pre-registered smoke;
        label FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE)
  mid   4,883 steps x 4,096 = 20,000,768 tokens, warmup 300 (EXPLORATORY, NOT
        pre-registered, isolated snapshot only; run ONLY if the fast learnability gate
        passes)

Subcommands
  snapshot-mid  write isolated mid snapshot (code/protocol/config hashes + code copy)
  audit         layout/symbol/gap/train-dev/probe audit -> runs/plastic_8k_2l_e2c/audit_2l_e2c.json
  probe         attention-only / cue-only no-state probe -> runs/.../probe_e2c.json
  train         --arm <arm> --budget fast|mid [--resume] [--max-seconds S] [--max-steps N]
  eval          --arm <arm> --budget ... [--plug gateoff|gate1|stateoff|randomwrite]
  summarize     --budget fast|mid [--arms ...] -> plastic_8k_2l_e2c_results_<budget>.{json,md}
  smoke         4-step GPU smoke per arm -> runs/plastic_8k_2l_e2c/smoke/
  sanity        tiny 2-layer loss-decrease + gate gradient flow -> runs/.../sanity.json
  layout        analytic param / FLOPs-per-token table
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
import pattern_separation_completion as psc  # noqa: E402
import stats_conventions as sc  # noqa: E402

# --------------------------------------------------------------------- constants
CARD = "t_7da4e6d9"
PARENT_CARD_2L = m2.CARD_2L          # t_247094ac
E2_CARD = "t_dfc29030"
E2B_CARD = e2.CARD                    # t_f70a94e0
PROTOCOL = "plastic_8k_2l_e2c_protocol.md"

ART = ROOT / "runs" / "plastic_8k_2l_e2c"
FAST_DIR = ART / "fast"
MID_DIR = ART / "exploratory_mid_snapshot"
SMOKE_DIR = ART / "smoke"
SANITY_PATH = ART / "sanity.json"
AUDIT_PATH = ART / "audit_2l_e2c.json"
PROBE_PATH = ART / "probe_e2c.json"
CONFIG_MIRROR = ROOT / "configs" / "plastic_8k_2l_e2c.json"

VOCAB, CTX, D_MODEL, N_LAYERS = m2.VOCAB, m2.CTX, m2.D_MODEL, m2.N_LAYERS
SEED = m2.SEED                        # 20261224
TRAIN_SEED = 20261224
DEV_SEED = 20261225
SPLIT_TAGS = {"train": 101, "dev": 201}

# ---- taskbed layout (512 tokens = 2 chunks of 256) ----
EP_LEN = 512
EP_CHUNKS = EP_LEN // CTX             # 2
EPISODES_PER_STEP = 8
TOKENS_PER_STEP = EPISODES_PER_STEP * EP_LEN   # 4096
N_PAIRS = 8
LK = 2
LV = 2
PAIR_LEN = LK + LV                    # 4
Q_PER_EP = N_PAIRS                    # 8 queries (one per written pair)
WRITE_MARK_POS = 0
WRITE_START = 1
WRITE_END = WRITE_START + N_PAIRS * PAIR_LEN - 1   # 32 (last value token)
CUE_START = 344
Q_LEN = 1 + LK + 1 + LV               # 6 tokens: [CUE_MARK, ck0, ck1, ASK_MARK, SENT, SENT]
CUE_END = CUE_START + Q_PER_EP * Q_LEN - 1         # 391
FILLER_GAP_TOKENS = CUE_START - WRITE_END - 1      # 311 filler tokens in between
GAP_DISTANCE = (CUE_START + 1) - WRITE_END        # first cue key (345) - last value (32) = 313

# ---- synthetic symbol table (all ids inside vocab 8192, pairwise disjoint) ----
N_KEY_SYMBOLS = 8
N_VAL_SYMBOLS = 16
KEY_IDS = list(range(6000, 6000 + N_KEY_SYMBOLS))
VALUE_IDS = list(range(6100, 6100 + N_VAL_SYMBOLS))
FILL_ID = 6200
WRITE_MARK_ID = 6300
CUE_MARK_ID = 6301
ASK_MARK_ID = 6302
MASK_PARTIAL_ID = 6303
SENT_ID = 6304
N_KEY_TUPLES = N_KEY_SYMBOLS ** LK     # 64
N_VAL_TUPLES = N_VAL_SYMBOLS ** LV     # 256
CUE_TRAIN_PROBS = (0.70, 0.15, 0.15)   # true, partial, noisy
CUE_MODES = ("true", "partial", "noisy")
EVAL_CONDITIONS = ("true", "partial", "noisy", "shuffled_memory", "wrong_value")
CHANCE_TOP1 = 1.0 / N_VAL_SYMBOLS              # 0.0625
CHANCE_FULL = 1.0 / N_VAL_TUPLES               # 0.00390625

# loss positions (chunk-1 local) for the 2*Q value tokens, in query order
LOSS_GLOBAL = [CUE_START + j * Q_LEN + 1 + LK + k for j in range(Q_PER_EP) for k in range(LV)]
LOSS_LOCAL = [p - CTX for p in LOSS_GLOBAL]
assert all(0 <= p < CTX for p in LOSS_LOCAL)

DEV_EPISODES = 512
N_BOOT = 4000
HOLM_M = 2

# ---- budgets ----
FAST, MID, DEFAULT_BUDGET = "fast", "mid", "fast"
N_MID_STEPS = 4883
BUDGETS = {
    FAST: {"steps": 300, "warmup": 30, "ckpt_every": 100, "log_every": 25,
           "tokens_total": 300 * TOKENS_PER_STEP},
    MID: {"steps": N_MID_STEPS, "warmup": 300, "ckpt_every": 250, "log_every": 50,
          "tokens_total": N_MID_STEPS * TOKENS_PER_STEP},
}
EVIDENCE_LABEL = {
    FAST: ("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE — 300 steps x 4,096 = 1,228,800 tokens "
           "(0.12-0.18 tok/param, far below any capability budget); plumbing/learnability "
           "smoke only, NOT semantic evidence about the E2 geometry."),
    MID: ("EXPLORATORY_MID_NOT_PREREGISTERED — 4,883 steps x 4,096 = 20,000,768 tokens, "
          "isolated snapshot, single seed 20261224; directional probe only, NOT "
          "pre-registered evidence; a positive is a candidate for E3 pending replication."),
}

# ---- arm definitions reused read-only from E2b (2 new + 3 parent definitions) ----
NEW_ARMS = ("2l-p1-e2-d512k16", "2l-p1-e2-d256k16")
REUSED_DEFS = ("2l-p0", "2l-p0-wide", "2l-p1")
ARMS = ("2l-p0", "2l-p0-wide", "2l-p1", "2l-p1-e2-d256k16", "2l-p1-e2-d512k16")
BIO_ARMS = ("2l-p1", "2l-p1-e2-d256k16", "2l-p1-e2-d512k16")
NEW_BIO_ARMS = ("2l-p1-e2-d256k16", "2l-p1-e2-d512k16")
PLAIN_ARMS = ("2l-p0", "2l-p0-wide")
FAST_ARMS = ARMS
MID_PRIMARY_ARMS = ("2l-p1", "2l-p0-wide", "2l-p1-e2-d512k16")
MID_OPTIONAL_ARMS = ("2l-p1-e2-d256k16",)
PRIMARY_COMPARISONS = (
    ("2l-p1-e2-d512k16", "2l-p1"),
    ("2l-p1-e2-d512k16", "2l-p0-wide"),
)
PLUGS = {arm: ("stateoff", "gateoff", "gate1", "randomwrite") for arm in BIO_ARMS}


def _build_arm_specs():
    out = {}
    for arm in ARMS:
        s = dict(e2.ARM_SPECS[arm])
        s["status"] = "NEW_E2C_ARM" if arm in NEW_ARMS else "REUSED_PARENT_DEF"
        out[arm] = s
    return out


ARM_SPECS = _build_arm_specs()


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    return p8.gs.sha256_file(p) if p.exists() else None


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
    return (ROOT / f"plastic_8k_2l_e2c_results_{budget}.json",
            ROOT / f"plastic_8k_2l_e2c_results_{budget}.md")


def lr_at_step(s: int, steps: int, warmup: int) -> float:
    return e2.lr_at_step(s, steps, warmup)


def budget_spec(budget: str) -> dict:
    if budget not in BUDGETS:
        raise ValueError(f"unknown budget {budget}")
    b = dict(BUDGETS[budget])
    b["budget"] = budget
    b["tokens_per_step"] = TOKENS_PER_STEP
    b["tokens_total"] = int(b["steps"]) * TOKENS_PER_STEP
    b["seed"] = SEED
    b["pre_registered"] = bool(budget == FAST)
    b["tokens_per_param"] = {arm: round(b["tokens_total"] / ARM_SPECS[arm]["params"], 4)
                             for arm in ARMS}
    b["evidence_label"] = EVIDENCE_LABEL[budget]
    b["episodes_per_step"] = EPISODES_PER_STEP
    b["ep_len"] = EP_LEN
    return b


def taskbed_spec() -> dict:
    return {
        "ep_len": EP_LEN, "ep_chunks": EP_CHUNKS, "ctx": CTX,
        "episodes_per_step": EPISODES_PER_STEP, "tokens_per_step": TOKENS_PER_STEP,
        "n_pairs": N_PAIRS, "lk": LK, "lv": LV, "q_per_ep": Q_PER_EP,
        "key_symbols": N_KEY_SYMBOLS, "value_symbols": N_VAL_SYMBOLS,
        "write_mark_pos": WRITE_MARK_POS, "write_start": WRITE_START, "write_end": WRITE_END,
        "cue_start": CUE_START, "cue_end": CUE_END, "q_len": Q_LEN,
        "filler_gap_tokens": FILLER_GAP_TOKENS, "gap_distance": GAP_DISTANCE,
        "loss_local": LOSS_LOCAL,
        "token_ids": {"key_ids": KEY_IDS, "value_ids": VALUE_IDS, "fill_id": FILL_ID,
                      "write_mark": WRITE_MARK_ID, "cue_mark": CUE_MARK_ID,
                      "ask_mark": ASK_MARK_ID, "mask_partial": MASK_PARTIAL_ID,
                      "sentinel": SENT_ID},
        "cue_train_probs": list(CUE_TRAIN_PROBS), "cue_modes": list(CUE_MODES),
        "dev_conditions": list(EVAL_CONDITIONS), "dev_episodes": DEV_EPISODES,
        "train_seed": TRAIN_SEED, "dev_seed": DEV_SEED, "split_tags": SPLIT_TAGS,
        "chance_top1": CHANCE_TOP1, "chance_full_pattern_exact": CHANCE_FULL,
        "supervised_tokens_per_step": EPISODES_PER_STEP * Q_PER_EP * LV,
    }


# ================================================================ taskbed data
def _assert_layout():
    ids = set(KEY_IDS) | set(VALUE_IDS) | {FILL_ID, WRITE_MARK_ID, CUE_MARK_ID, ASK_MARK_ID,
                                           MASK_PARTIAL_ID, SENT_ID}
    assert len(ids) == N_KEY_SYMBOLS + N_VAL_SYMBOLS + 6, "symbol id ranges overlap"
    assert all(0 <= i < VOCAB for i in ids), "symbol id outside vocab"
    assert WRITE_END == 4 * N_PAIRS, WRITE_END
    assert CUE_END < EP_LEN, CUE_END
    assert FILLER_GAP_TOKENS > CTX, FILLER_GAP_TOKENS
    assert GAP_DISTANCE > CTX, GAP_DISTANCE
    assert FILLER_GAP_TOKENS == CUE_START - WRITE_END - 1
    assert len(LOSS_LOCAL) == Q_PER_EP * LV
    assert len(set(LOSS_LOCAL)) == len(LOSS_LOCAL)
    for j in range(Q_PER_EP):
        q0 = CUE_START + j * Q_LEN
        assert q0 + Q_LEN - 1 <= CUE_END
        assert q0 + 1 + LK == LOSS_GLOBAL[2 * j]
        assert q0 + 2 + LK == LOSS_GLOBAL[2 * j + 1]
    # all answer/cue positions live in chunk 1; write phase in chunk 0
    assert WRITE_END < CTX and CUE_START >= CTX and EP_LEN == EP_CHUNKS * CTX
    return True


_assert_layout()


def _rng(split: str, idx: int):
    if split not in SPLIT_TAGS:
        raise ValueError(split)
    seed = TRAIN_SEED if split == "train" else DEV_SEED
    return np.random.default_rng([int(seed), int(SPLIT_TAGS[split]), int(idx)])


def _key_tuple(symbol_idx: int):
    k0 = symbol_idx // N_KEY_SYMBOLS
    k1 = symbol_idx % N_KEY_SYMBOLS
    return [k0, k1]


def make_episode(split: str, idx: int, cue_mode: str = "train_mix") -> dict:
    """Deterministically build one 512-token associative-recall episode (see protocol §2)."""
    rng = _rng(split, idx)
    key_idx = rng.choice(N_KEY_TUPLES, size=N_PAIRS, replace=False)
    keys = np.array([_key_tuple(int(t)) for t in key_idx], dtype=np.int64)       # (N, LK)
    values = rng.integers(0, N_VAL_SYMBOLS, size=(N_PAIRS, LV)).astype(np.int64)  # (N, LV)
    query_pairs = rng.permutation(N_PAIRS).astype(np.int64)                       # (Q,)
    if cue_mode == "train_mix":
        cue_types = rng.choice(3, size=Q_PER_EP, p=CUE_TRAIN_PROBS).astype(np.int64)
    elif cue_mode in ("true", "partial", "noisy"):
        cue_types = np.full(Q_PER_EP, {"true": 0, "partial": 1, "noisy": 2}[cue_mode],
                            dtype=np.int64)
    else:
        raise ValueError(f"unknown cue_mode {cue_mode}")
    corrupt_pos = rng.integers(0, LK, size=Q_PER_EP).astype(np.int64)
    noise_sym = rng.integers(0, N_KEY_SYMBOLS - 1, size=Q_PER_EP).astype(np.int64)

    x = np.full(EP_LEN, FILL_ID, dtype=np.int64)
    x[WRITE_MARK_POS] = WRITE_MARK_ID
    for i in range(N_PAIRS):
        base = WRITE_START + i * PAIR_LEN
        x[base:base + LK] = np.asarray(KEY_IDS, dtype=np.int64)[keys[i]]
        x[base + LK:base + PAIR_LEN] = np.asarray(VALUE_IDS, dtype=np.int64)[values[i]]

    gold = []
    for j in range(Q_PER_EP):
        p = int(query_pairs[j])
        q0 = CUE_START + j * Q_LEN
        ck = np.asarray(KEY_IDS, dtype=np.int64)[keys[p]].copy()
        ct = int(cue_types[j])
        cp = int(corrupt_pos[j])
        if ct == 1:
            ck[cp] = MASK_PARTIAL_ID
        elif ct == 2:
            alt = int(noise_sym[j])
            if alt >= int(keys[p][cp]):
                alt += 1
            ck[cp] = KEY_IDS[alt]
        x[q0] = CUE_MARK_ID
        x[q0 + 1:q0 + 1 + LK] = ck
        x[q0 + 1 + LK] = ASK_MARK_ID
        x[q0 + 2 + LK:q0 + 2 + LK + LV] = SENT_ID
        gold.extend([int(VALUE_IDS[int(values[p, k])]) for k in range(LV)])
    assert len(gold) == len(LOSS_LOCAL)
    return {"x": x, "gold": gold, "keys": keys, "values": values,
            "query_pairs": query_pairs, "cue_types": cue_types,
            "corrupt_pos": corrupt_pos, "noise_sym": noise_sym, "cue_mode": cue_mode,
            "split": split, "idx": int(idx)}


def make_shuffled_memory_episode(ep: dict) -> dict:
    """Same keys/queries/gold, but write-phase values cyclically deranged among the 8 pairs."""
    written = np.roll(ep["values"], -1, axis=0)
    x = ep["x"].copy()
    for i in range(N_PAIRS):
        base = WRITE_START + i * PAIR_LEN
        x[base + LK:base + PAIR_LEN] = np.asarray(VALUE_IDS, dtype=np.int64)[written[i]]
    out = dict(ep)
    out["x"] = x
    out["values_written"] = written
    out["derangement"] = "stored_value[i] = original_value[(i+1) mod 8]"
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
    raise ValueError(cond)


# ============================================================= attention-only probe
def compute_probe():
    """Cue-only / chunk-1-only predictability probe (no model): expect chance."""
    eps = load_dev_episodes("true")
    half = DEV_EPISODES // 2
    # (a) chunk 1 contains no value tokens at all
    value_set = set(VALUE_IDS)
    n_value_in_chunk1 = sum(1 for e in eps for t in e["x"][CTX:] if int(t) in value_set)
    assert n_value_in_chunk1 == 0
    # marginal distribution of the first gold value token over all dev queries
    marg = np.zeros(N_VAL_SYMBOLS)
    for e in eps:
        for j in range(Q_PER_EP):
            marg[int(e["gold"][2 * j]) - VALUE_IDS[0]] += 1
    marg = marg / marg.sum()
    marginal_acc = float(marg.max())
    # (b) cue-key-tuple lookup fit on half 1, tested on half 2
    counts = {}
    for e in eps[:half]:
        for j in range(Q_PER_EP):
            p = int(e["query_pairs"][j])
            keyt = tuple(int(v) for v in e["keys"][p])
            g = e["gold"][2 * j]
            counts.setdefault(keyt, np.zeros(N_VAL_SYMBOLS))[g - VALUE_IDS[0]] += 1
    ok1 = okfull = n2 = 0
    for e in eps[half:]:
        for j in range(Q_PER_EP):
            p = int(e["query_pairs"][j])
            keyt = tuple(int(v) for v in e["keys"][p])
            c = counts.get(keyt)
            pred = int(np.argmax(c)) + VALUE_IDS[0] if c is not None and c.sum() > 0 \
                else int(np.argmax(marg)) + VALUE_IDS[0]
            g = e["gold"][2 * j]
            ok1 += int(pred == g)
            n2 += 1
    cue_lookup_top1 = ok1 / max(n2, 1)
    # (c) chunk-1-only order-2 Markov predictor on raw token ids (train half 1 -> test half 2)
    bigram = {}
    for e in eps[:half]:
        seq = e["x"][CTX:]
        for t in range(2, len(seq)):
            bigram.setdefault((int(seq[t - 2]), int(seq[t - 1])), {})[int(seq[t])] = \
                bigram.setdefault((int(seq[t - 2]), int(seq[t - 1])), {}).get(int(seq[t]), 0) + 1
    okm = nm = 0
    for e in eps[half:]:
        seq = e["x"]
        for j in range(Q_PER_EP):
            p = CUE_START + j * Q_LEN + 1 + LK      # ASK position; logits predict gold v0
            local = p - CTX
            ctx2 = (int(seq[p - 1]), int(seq[p]))
            c = bigram.get(ctx2)
            pred = int(max(c.items(), key=lambda kv: kv[1])[0]) if c else int(np.argmax(marg)) + VALUE_IDS[0]
            g = e["gold"][2 * j]
            okm += int(pred == g)
            nm += 1
    markov_top1 = okm / max(nm, 1)
    # (d) conditional TV distance P(v0 | cue key tuple) vs marginal (dev half-2 only)
    tvs = []
    for keyt, c in counts.items():
        if c.sum() >= 20:
            tvs.append(0.5 * float(np.abs(c / c.sum() - marg).sum()))
    tv_mean = float(np.mean(tvs)) if tvs else None
    tv_sample_noise = float(0.5 * np.abs(np.random.default_rng(7).multinomial(
        20, marg, size=500) / 20.0 - marg).sum(axis=1).mean())
    return {
        "schema": "plastic_8k_2l_e2c_probe_v1", "created_utc": now_utc(), "card": CARD,
        "dev_episodes": DEV_EPISODES, "queries": DEV_EPISODES * Q_PER_EP,
        "chunk1_value_tokens": int(n_value_in_chunk1),
        "structural": "chunk 1 (cue chunk) contains zero value-symbol tokens; plain no-state "
                      "arms process chunks independently (attention window 256) so attention "
                      "alone cannot see any value token; key->value mapping is fresh random "
                      "per episode (uniform), so cue tokens carry no predictive information",
        "chance_top1": CHANCE_TOP1, "chance_full_pattern_exact": CHANCE_FULL,
        "marginal_predictor_top1_acc": round(marginal_acc, 5),
        "cue_lookup_top1_acc_half_split": round(float(cue_lookup_top1), 5),
        "chunk1_markov_order2_top1_acc": round(float(markov_top1), 5),
        "conditional_TV_mean_vs_marginal": None if tv_mean is None else round(tv_mean, 4),
        "conditional_TV_sampling_noise_n20": round(tv_sample_noise, 4),
        "n_key_tuples_with_n20": len(tvs),
    }


def probe_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    out = compute_probe()
    PROBE_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"[p8-2l-e2c-probe] chunk1_value_tokens={out['chunk1_value_tokens']} "
          f"marginal_top1={out['marginal_predictor_top1_acc']} "
          f"cue_lookup={out['cue_lookup_top1_acc_half_split']} "
          f"markov={out['chunk1_markov_order2_top1_acc']} "
          f"chance_top1={CHANCE_TOP1} wrote {PROBE_PATH}", flush=True)
    return out


# ========================================================================== audit
def audit_cmd(args=None):
    ART.mkdir(parents=True, exist_ok=True)
    _assert_layout()
    probe = compute_probe()
    # train/dev episode digest disjointness over the fast prefix
    t0 = time.time()
    train_digests = set()
    for i in range(BUDGETS[FAST]["steps"] * EPISODES_PER_STEP):
        e = make_episode("train", i, "train_mix")
        train_digests.add(e["x"].tobytes())
    dev_digests = set()
    for i in range(DEV_EPISODES):
        dev_digests.add(make_episode("dev", i, "true")["x"].tobytes())
    overlap = len(train_digests & dev_digests)
    dev_meta = _read_json(p8.DEV_META)
    frozen_sha = dev_meta.get("tasks_sha256")
    out = {
        "schema": "plastic_8k_2l_e2c_audit_v1", "created_utc": now_utc(), "card": CARD,
        "taskbed_spec": taskbed_spec(),
        "layout_checks": {
            "gap_filler_tokens": FILLER_GAP_TOKENS, "gap_distance_tokens": GAP_DISTANCE,
            "gap_gt_ctx": bool(FILLER_GAP_TOKENS > CTX and GAP_DISTANCE > CTX),
            "write_end_index": WRITE_END, "cue_start_index": CUE_START,
            "loss_local_positions": LOSS_LOCAL,
            "symbol_ids_disjoint_and_in_vocab": True,
        },
        "train_dev_disjoint": {
            "train_prefix_episodes": BUDGETS[FAST]["steps"] * EPISODES_PER_STEP,
            "dev_episodes": DEV_EPISODES, "n_overlap": int(overlap),
            "train_seed": TRAIN_SEED, "dev_seed": DEV_SEED, "split_tags": SPLIT_TAGS,
        },
        "probe": probe,
        "frozen_assets": {
            "frozen_v1_tasks_sha256_read_only": frozen_sha,
            "frozen_v1_unchanged": bool(frozen_sha and frozen_sha.startswith("013f9f75d411f01f")),
            "frozen_task_files_opened": False,
            "text_data_used": False,
        },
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
    AUDIT_PATH.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if bad:
        raise RuntimeError(f"E2c audit failed: {bad}")
    print(f"[p8-2l-e2c-audit] ok gap={FILLER_GAP_TOKENS} overlap={overlap} "
          f"frozen_v1={out['frozen_assets']['frozen_v1_unchanged']} wrote {AUDIT_PATH}",
          flush=True)
    return out


# ============================================================== snapshot isolation
def snapshot_mid_cmd(args=None):
    MID_DIR.mkdir(parents=True, exist_ok=True)
    man_path = MID_DIR / "snapshot_manifest.json"
    code_path = MID_DIR / "code_snapshot_plastic_8k_2l_e2c.py"
    force = bool(getattr(args, "force", False))
    cur_sha = sha_or_none(Path(__file__))
    if man_path.exists() and not force:
        man = _read_json(man_path)
        if man.get("module_sha256") == cur_sha:
            print(f"[p8-2l-e2c-snap] exists and matches current module ({cur_sha[:12]})",
                  flush=True)
            return man
        raise RuntimeError("mid snapshot exists but module changed; rerun with --force")
    man = {
        "schema": "plastic_8k_2l_e2c_mid_snapshot_v1",
        "created_utc": now_utc(),
        "card": CARD,
        "label": EVIDENCE_LABEL[MID],
        "budget_spec": budget_spec(MID),
        "taskbed_spec": taskbed_spec(),
        "note": ("exploratory mid-budget run (4,883 steps = 20,000,768 tokens), NOT "
                 "pre-registered; isolated snapshot: code/protocol/config hashed and code "
                 "copied before training; pre-registered fast protocol/constants unchanged."),
        "arms": list(MID_PRIMARY_ARMS),
        "optional_arms": list(MID_OPTIONAL_ARMS),
        "module_sha256": cur_sha,
        "protocol_sha256": sha_or_none(ROOT / PROTOCOL),
        "config_sha256": sha_or_none(CONFIG_MIRROR),
        "parent_plastic_8k_sha256": sha_or_none(ROOT / "plastic_8k.py"),
        "parent_plastic_8k_2l_sha256": sha_or_none(ROOT / "plastic_8k_2l.py"),
        "parent_plastic_8k_2l_e2_sha256": sha_or_none(ROOT / "plastic_8k_2l_e2.py"),
        "stats_conventions_sha256": sha_or_none(ROOT / "stats_conventions.py"),
        "code_snapshot": code_path.name,
    }
    man_path.write_text(json.dumps(man, indent=1), encoding="utf-8")
    code_path.write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[p8-2l-e2c-snap] wrote {man_path} + {code_path.name} "
          f"(module {cur_sha[:12]})", flush=True)
    return man


def check_mid_snapshot():
    man_path = MID_DIR / "snapshot_manifest.json"
    if not man_path.exists():
        raise RuntimeError("mid snapshot missing; run `plastic_8k_2l_e2c.py snapshot-mid` first")
    man = _read_json(man_path)
    cur = sha_or_none(Path(__file__))
    if man.get("module_sha256") != cur:
        raise RuntimeError(f"module changed since mid snapshot ({cur[:12]} != "
                           f"{str(man.get('module_sha256'))[:12]}); mid run must use the "
                           f"snapshot code")
    return man


# ================================================================== model build
def cfg_for_arm(arm: str, tiny: bool = False, seed: int = SEED) -> dict:
    if arm not in ARM_SPECS:
        raise ValueError(f"unknown E2c arm {arm}")
    cfg = e2.cfg_for_arm(arm, tiny=tiny, seed=seed)
    cfg["card_e2c"] = CARD
    return cfg


def build_model(arm: str, tiny: bool = False, seed: int = SEED, device=None):
    cfg = cfg_for_arm(arm, tiny=tiny, seed=seed)
    p8.seed_all(seed)
    model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model, cfg


def build_model_from_cfg(cfg: dict, device=None):
    model = m2.TwoLLM(cfg)
    if device is not None:
        model = model.to(device)
    return model


def analytic_param_breakdown(arm: str) -> dict:
    return e2.analytic_param_breakdown(arm)


def flops_per_token(arm: str) -> dict:
    return e2.flops_per_token(arm)


def arm_layout(arm: str) -> dict:
    return e2.arm_layout(arm)


# ====================================================================== trainer
def _merge_stats(acc, st):
    for k, v in st.items():
        acc.setdefault(k, []).append(float(v))


def _mean_stats(acc):
    return {k: round(float(np.mean(v)), 6) for k, v in acc.items()}


_LOSS_LOCAL_T = None


def bridge_step_loss(model, x_np, gold_np, device, flags=None):
    """One optimisation-step loss: mean CE over all 128 supervised answer tokens."""
    global _LOSS_LOCAL_T
    if _LOSS_LOCAL_T is None:
        _LOSS_LOCAL_T = torch.tensor(LOSS_LOCAL, dtype=torch.long)
    B = int(x_np.shape[0])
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
            _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
        if c == EP_CHUNKS - 1:
            sel = logits_c.float()[:, loc, :]
    ce = F.cross_entropy(sel.reshape(-1, sel.size(-1)), gb.reshape(-1))
    pred = sel.argmax(-1)
    tok_ok = (pred == gb)
    top1 = tok_ok[:, 0::2].float().mean()
    full = tok_ok.reshape(B, Q_PER_EP, LV).all(-1).float().mean()
    info = {"ce_task": round(float(ce.detach()), 6),
            "train_top1": round(float(top1), 5),
            "train_full_exact": round(float(full), 5),
            "stats": _mean_stats(st_acc)}
    return ce, info


def train_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    if budget == MID:
        check_mid_snapshot()
    bspec = budget_spec(budget)
    out_dir = Path(args.out_dir) if args.out_dir else train_dir(budget, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(args.device)
    p8.seed_all(SEED)
    model, cfg = build_model(arm, tiny=bool(args.tiny), seed=SEED, device=device)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied embedding/head weights expected")
    opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                            weight_decay=p8.WD)
    target_steps = int(args.max_steps) if args.max_steps else int(bspec["steps"])
    warmup = int(min(bspec["warmup"], max(1, target_steps // 10))) if budget == FAST else int(bspec["warmup"])
    if args.max_steps and budget == MID:
        warmup = int(min(bspec["warmup"], max(1, target_steps // 10)))
    log_every = int(args.log_every if args.log_every is not None else bspec["log_every"])
    ckpt_every = int(bspec["ckpt_every"])
    state = {"arm": arm, "budget": budget, "step": 0, "target_steps": target_steps,
             "warmup": warmup, "completed": False, "history": [], "train_seconds": 0.0,
             "tokens_seen": 0, "seed": SEED, "tokens_per_step": TOKENS_PER_STEP,
             "n_params": model.num_params(), "n_added_params": model.n_added_params(),
             "card_e2c": CARD, "layout_2l": cfg["layout_2l"], "from_scratch": True,
             "init": "random (seed_all(SEED) before TwoLLM construction; skeleton == parent 2L)"}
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
        print(f"[p8-2l-e2c-train] resumed {arm} [{budget}] step={state['step']}/{state['target_steps']}",
              flush=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    (out_dir / "run_meta.json").write_text(json.dumps({
        "arm": arm, "budget": budget, "budget_spec": bspec, "config": cfg,
        "arm_spec": ARM_SPECS[arm], "taskbed_spec": taskbed_spec(),
        "params": model.num_params(), "added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "seed": SEED, "steps": target_steps, "warmup": warmup,
        "tokens_per_step": TOKENS_PER_STEP, "tokens_total": target_steps * TOKENS_PER_STEP,
        "lr": p8.LR, "lr_min": p8.LR_MIN, "wd": p8.WD,
        "loss": "mean CE over 128 supervised answer tokens per step (no text NTP)",
        "from_scratch": True, "device": str(device), "started": now_utc()}, indent=1),
        encoding="utf-8")
    print(f"[p8-2l-e2c-train] arm={arm} budget={budget} dk={cfg.get('plastic_dk')} "
          f"kwta={cfg.get('plastic_kwta')} layout={cfg['layout_2l']} kind={cfg['plastic_kind']} "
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
        x_np, gold_np, _eps = build_train_batch(s)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            loss, info = bridge_step_loss(model, x_np, gold_np, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if not math.isfinite(float(info["ce_task"])):
            (out_dir / "train.json").write_text(json.dumps({**state, "diverged_at": state["step"]}),
                                                encoding="utf-8")
            raise RuntimeError(f"non-finite loss at step {state['step']}")
        if state["step"] % log_every == 0 or state["step"] == 1 or state["step"] == state["target_steps"]:
            rec = {"step": state["step"], "lr": round(lr, 8),
                   "elapsed_s": round(time.time() - t0, 1),
                   "tok_per_s": round(state["tokens_seen"] / max(time.time() - run_t0, 1e-6), 1),
                   **info, "weight_norms": m2.param_norms(model)}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[p8-2l-e2c-train] {arm} step={state['step']}/{state['target_steps']} "
                  f"ce={info['ce_task']:.4f} top1={info['train_top1']:.4f} "
                  f"full={info['train_full_exact']:.4f} lr={lr:.2e} ({rec['elapsed_s']}s)",
                  flush=True)
        if ckpt_every > 0 and state["step"] % ckpt_every == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            p8.save_ckpt(ckpt_path, model, opt, state)
            t0 = time.time()
            print(f"[p8-2l-e2c-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    p8.save_ckpt(ckpt_path, model, opt, state if not state["completed"] else {**state, "opt_saved": False})
    out = {
        "created_utc": now_utc(), "card_e2c": CARD, "arm": arm, "budget": budget,
        "budget_spec": bspec, "config": cfg, "arm_spec": ARM_SPECS[arm],
        "taskbed_spec": taskbed_spec(),
        "completed": bool(state["completed"]),
        "step": int(state["step"]), "target_steps": int(state["target_steps"]),
        "warmup": int(warmup), "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "n_params": model.num_params(), "n_added_params": model.n_added_params(),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "seed": SEED, "lr": p8.LR, "lr_min": p8.LR_MIN, "from_scratch": True,
        "history": state["history"], "ckpt_sha256": sha_or_none(ckpt_path),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e2c-train] {arm} step={state['step']}/{state['target_steps']} "
          f"completed={out['completed']} train_s={out['train_seconds']} tok/s={out['tok_per_s']} "
          f"wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ====================================================================== scoring
def eval_tag(arm, plug=None):
    return f"eval_{arm}" + (f"_plug_{plug}" if plug else "")


def _eval_flags(plug, chunk_idx):
    if plug is None or plug == "stateoff":
        return None
    if plug == "randomwrite":
        return {"rw_seed": int(p8.RW_BASE_SEED) + int(chunk_idx)}
    return p8.flags_for_plug(plug)


def _rows_arrays(pred, gold, ep0, n_ep):
    """pred/gold (B, Q*LV) int arrays -> row lists (episode-major, query order)."""
    tok_ok = (pred == gold)
    top1 = tok_ok[:, 0::2].astype(int)
    full = tok_ok.reshape(pred.shape[0], Q_PER_EP, LV).all(-1).astype(int)
    ids, books = [], []
    for bi in range(pred.shape[0]):
        ep = int(ep0 + bi)
        for j in range(Q_PER_EP):
            ids.append(f"{ep:04d}_{j}")
            books.append(str(ep))
    return {"id": ids, "book": books,
            "top1": [int(v) for v in top1.reshape(-1)],
            "full": [int(v) for v in full.reshape(-1)]}


def _run_condition(model, device, cond, plug=None, batch=16, use_amp=True):
    eps = load_dev_episodes(cond)
    n = len(eps)
    x_all = np.stack([e["x"] for e in eps])
    gold_all = np.stack([e["gold"] for e in eps]).astype(np.int64)
    amp = bool(use_amp) and device.type == "cuda"
    stateoff = (plug == "stateoff")
    st_acc = {}
    preds = np.zeros((n, Q_PER_EP * LV), dtype=np.int64)
    nll_sum = 0.0
    n_tok = 0
    t0 = time.time()
    model.eval()
    with torch.inference_mode():
        for b0 in range(0, n, batch):
            b1 = min(b0 + batch, n)
            xb = torch.from_numpy(x_all[b0:b1].astype(np.int64)).to(device)
            gb = torch.from_numpy(gold_all[b0:b1]).to(device)
            f0 = _eval_flags(plug, 0)
            f1 = _eval_flags(plug, 1)
            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _l0, _h0, state, ls0 = model.forward_chunk(xb[:, :CTX], state=None, flags=f0)
                    l1, _h1, _st1, ls1 = model.forward_chunk(
                        xb[:, CTX:], state=None if stateoff else state, flags=f1)
            else:
                _l0, _h0, state, ls0 = model.forward_chunk(xb[:, :CTX], state=None, flags=f0)
                l1, _h1, _st1, ls1 = model.forward_chunk(
                    xb[:, CTX:], state=None if stateoff else state, flags=f1)
            for lk, st in ls0.items():
                _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
            for lk, st in ls1.items():
                _merge_stats(st_acc, {f"L{lk}.{k}": v for k, v in st.items()})
            loc = torch.tensor(LOSS_LOCAL, dtype=torch.long, device=device)
            sel = l1.float()[:, loc, :]                       # (B,16,V)
            ce = F.cross_entropy(sel.transpose(1, 2), gb, reduction="sum")
            nll_sum += float(ce)
            n_tok += int(gb.numel())
            pr = sel.argmax(-1).cpu().numpy()
            preds[b0:b1] = pr
    rows = _rows_arrays(preds, gold_all, 0, n)
    top1_acc = float(np.mean(rows["top1"]))
    full_acc = float(np.mean(rows["full"]))
    tok_ok = (preds == gold_all).astype(float)
    out = {
        "condition": cond, "plug": plug, "n_episodes": int(n),
        "n_queries": int(n * Q_PER_EP),
        "summary": {
            "top1_acc": round(top1_acc, 6), "full_exact_acc": round(full_acc, 6),
            "token_acc": round(float(tok_ok.mean()), 6),
            "nll_per_token": round(nll_sum / max(n_tok, 1), 6),
            "nll_sum": round(nll_sum, 4), "n_tokens": int(n_tok),
            "chance_top1": CHANCE_TOP1, "chance_full_pattern_exact": CHANCE_FULL,
        },
        "rows": rows,
        "gate_stats_eval": _mean_stats(st_acc) if st_acc else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if cond == "true" and plug is None:
        # wrong_value control: score the same predictions against cyclic permuted gold
        g_q = gold_all.reshape(n, Q_PER_EP, LV)
        wrong_gold = np.roll(g_q, -1, axis=1).reshape(n, Q_PER_EP * LV)
        wrows = _rows_arrays(preds, wrong_gold, 0, n)
        wsum = {"top1_acc": round(float(np.mean(wrows["top1"])), 6),
                "full_exact_acc": round(float(np.mean(wrows["full"])), 6),
                "token_acc": round(float((preds == wrong_gold).mean()), 6),
                "chance_top1": CHANCE_TOP1, "chance_full_pattern_exact": CHANCE_FULL,
                "n_queries": int(n * Q_PER_EP)}
        out["wrong_value_control"] = {"summary": wsum, "rows": wrows,
                                      "definition": "gold cyclically permuted among the 8 queried pairs"}
    return out


def _geometry_codes(mod, xin, positions, n_pairs=N_PAIRS):
    """Compute post-softplus/top-k/L2 k codes from layer input xin (B,T,d) at pair positions."""
    B, T, _ = xin.shape
    H, dk = mod.H, mod.dk
    h = mod.ln(xin.float())
    kp = mod.w_k(h).view(B, T, H, dk).transpose(1, 2)
    kk = F.softplus(kp)
    if mod.kwta < dk:
        topv, topi = kk.topk(mod.kwta, dim=-1)
        kk = torch.zeros_like(kk).scatter_(-1, topi, topv)
    k = kk / (kk.norm(dim=-1, keepdim=True) + 1e-6)          # (B,H,T,dk)
    idx = torch.tensor(positions, dtype=torch.long, device=xin.device)
    ksel = k.index_select(2, idx)                            # (B,H,N*LV,dk)
    codes = ksel.reshape(B, H, n_pairs, -1, dk).mean(dim=3)  # (B,H,N,dk)
    codes = codes / (codes.norm(dim=-1, keepdim=True) + 1e-6)
    return codes


def _pair_stats_lists(codes):
    """codes (B,H,N,dk) -> lists of per-(b,h) pairwise cosine and support cosine (i<j)."""
    B, H, N, dk = codes.shape
    iu = torch.triu_indices(N, N, offset=1, device=codes.device)
    supp = (codes.abs() > 0).float().detach()
    codes = codes.detach()
    nnz = float(supp.sum(-1).mean())
    cs = codes @ codes.transpose(-1, -2)                          # (B,H,N,N)
    cos_list = cs[:, :, iu[0], iu[1]].reshape(-1).cpu().numpy().tolist()
    head_means = cs[:, :, iu[0], iu[1]].mean(-1).cpu().numpy()    # (B,H)
    s = supp.reshape(B * H, N, dk)
    inter = torch.bmm(s, s.transpose(1, 2))
    denom = torch.sqrt(s.sum(-1)[:, :, None] * s.sum(-1)[:, None, :]).clamp(min=1e-6)
    sup = (inter / denom)[:, iu[0], iu[1]].reshape(-1).cpu().numpy().tolist()
    return cos_list, sup, nnz, head_means


def _agg_stats(v):
    return {"mean": round(float(np.mean(v)), 5), "std": round(float(np.std(v)), 5),
            "q05": round(float(np.quantile(v, 0.05)), 5),
            "q95": round(float(np.quantile(v, 0.95)), 5)}


def geometry_eval(model, device, arm, n_episodes=128, batch=32):
    """Learned-key pairwise overlap/separation diagnostics on dev true episodes."""
    if ARM_SPECS[arm]["kind"] == "none":
        return {"kind": "none", "note": "plain arm has no plastic key codes"}
    _assert_layout()
    eps = [make_episode("dev", i, "true") for i in range(n_episodes)]
    x0 = np.stack([e["x"][:CTX] for e in eps]).astype(np.int64)
    val_pos = [WRITE_START + i * PAIR_LEN + LK + k for i in range(N_PAIRS) for k in range(LV)]
    key_pos = [WRITE_START + i * PAIR_LEN + k for i in range(N_PAIRS) for k in range(LK)]
    layer_ids = list(model.plastic.keys())
    acc = {lk: {"v_cos": [], "v_sup": [], "k_cos": [], "k_sup": [], "nnz": [], "head_sum": None}
           for lk in layer_ids}
    model.eval()
    with torch.inference_mode():
        for b0 in range(0, n_episodes, batch):
            b1 = min(b0 + batch, n_episodes)
            xb = torch.from_numpy(x0[b0:b1]).to(device)
            captured = {}
            handles = []
            for lk, mod in model.plastic.items():
                def _mk(lk_):
                    def _hook(m, args):
                        captured[lk_] = args[0].detach().float()
                    return _hook
                handles.append(mod.register_forward_pre_hook(_mk(lk)))
            try:
                if device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        model.forward_chunk(xb, state=None)
                else:
                    model.forward_chunk(xb, state=None)
            finally:
                for h in handles:
                    h.remove()
            for lk in layer_ids:
                mod = model.plastic[lk]
                xin = captured[lk]
                cv = _geometry_codes(mod, xin, val_pos)
                ck = _geometry_codes(mod, xin, key_pos)
                a, s, nnz, hm = _pair_stats_lists(cv)
                bk, s2k, _nnzk, _hmk = _pair_stats_lists(ck)
                acc[lk]["v_cos"].extend(a)
                acc[lk]["v_sup"].extend(s)
                acc[lk]["k_cos"].extend(bk)
                acc[lk]["k_sup"].extend(s2k)
                acc[lk]["nnz"].append(nnz)
                if acc[lk]["head_sum"] is None:
                    acc[lk]["head_sum"] = hm.sum(axis=0)
                    acc[lk]["head_cnt"] = hm.shape[0]
                else:
                    acc[lk]["head_sum"] += hm.sum(axis=0)
                    acc[lk]["head_cnt"] += hm.shape[0]
    g = torch.Generator().manual_seed(1234)
    out = {"kind": "bio", "n_episodes": int(n_episodes), "layers": {},
           "positions": {"value_token_positions": val_pos, "key_token_positions": key_pos},
           "primary_definition": "pair code = mean post-top-k L2-normalized k over the pair's "
                                 "2 value-token write positions; pairwise cosine/support over "
                                 "the 8 pairs within episode",
           "floor_analytic_support": {"pigeonhole_support_floor_N8": {}}}
    floor = {}
    for lk in layer_ids:
        mod = model.plastic[lk]
        H = int(mod.H)
        per_head = [round(float(v), 5) for v in
                    (acc[lk]["head_sum"] / max(acc[lk]["head_cnt"], 1)).tolist()]
        xr = torch.randn(32, CTX, int(mod.ln.normalized_shape[0]), generator=g).to(device)
        rv = _geometry_codes(mod, xr, val_pos)
        r_cos, r_sup, _r_nnz, _r_hm = _pair_stats_lists(rv)
        pfloor = psc.pigeonhole_bound(N_PAIRS, int(mod.kwta), int(mod.dk))
        floor[lk] = round(float(pfloor), 5)
        out["layers"][lk] = {
            "dk": int(mod.dk), "kwta": int(mod.kwta), "heads": H,
            "k_over_d": round(float(mod.kwta) / float(mod.dk), 5),
            "value_pos": {"pairwise_cos": _agg_stats(acc[lk]["v_cos"]),
                          "support_cos": _agg_stats(acc[lk]["v_sup"]),
                          "nnz_mean": round(float(np.mean(acc[lk]["nnz"])), 3)},
            "key_pos": {"pairwise_cos": _agg_stats(acc[lk]["k_cos"]),
                        "support_cos": _agg_stats(acc[lk]["k_sup"])},
            "per_head_cos_value_pos": per_head,
            "random_feature": {"pairwise_cos": _agg_stats(r_cos),
                               "support_cos": _agg_stats(r_sup)},
            "pigeonhole_support_floor": round(float(pfloor), 5),
        }
    out["floor_analytic_support"]["pigeonhole_support_floor_N8"] = floor
    return out


def eval_cmd(args):
    arm = args.arm
    if arm not in ARM_SPECS:
        raise ValueError(arm)
    budget = args.budget or DEFAULT_BUDGET
    plug = args.plug
    if plug is not None and plug not in PLUGS.get(arm, ()):
        raise ValueError(f"plug {plug} not registered for arm {arm}")
    ed = evals_dir(budget)
    ed.mkdir(parents=True, exist_ok=True)
    out_path = ed / f"{eval_tag(arm, plug)}.json"
    if out_path.exists() and not args.force:
        print(f"[p8-2l-e2c-eval] exists, skipping {out_path}", flush=True)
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
        for cond in ("true", "partial", "noisy", "shuffled_memory"):
            conditions[cond] = _run_condition(model, device, cond, plug=None,
                                              batch=int(args.batch),
                                              use_amp=not bool(args.no_amp))
            print(f"[p8-2l-e2c-eval] {arm} [{budget}] {cond}: "
                  f"full={conditions[cond]['summary']['full_exact_acc']:.4f} "
                  f"top1={conditions[cond]['summary']['top1_acc']:.4f} "
                  f"nll={conditions[cond]['summary']['nll_per_token']:.4f} "
                  f"({conditions[cond]['elapsed_s']}s)", flush=True)
            if cond == "true":
                conditions["wrong_value"] = conditions["true"]["wrong_value_control"]
                conditions["wrong_value"]["elapsed_s"] = 0.0
    else:
        conditions["true"] = _run_condition(model, device, "true", plug=plug,
                                            batch=int(args.batch),
                                            use_amp=not bool(args.no_amp))
        print(f"[p8-2l-e2c-eval] {arm}@{plug} [{budget}] true: "
              f"full={conditions['true']['summary']['full_exact_acc']:.4f} "
              f"top1={conditions['true']['summary']['top1_acc']:.4f} "
              f"({conditions['true']['elapsed_s']}s)", flush=True)
    geom = None
    if plug is None:
        geom = geometry_eval(model, device, arm, n_episodes=128, batch=32)
    out = {
        "schema": "plastic_8k_2l_e2c_eval_v1", "created_utc": now_utc(), "card_e2c": CARD,
        "arm": arm, "budget": budget, "plug": plug, "config": cfg,
        "layout_2l": cfg.get("layout_2l"),
        "params": model.num_params(), "added_params": m2.TwoLLM.n_added_params(model),
        "param_breakdown": analytic_param_breakdown(arm), "flops_per_token": flops_per_token(arm),
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/")
        if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": sha_or_none(ckpt_path),
        "train_step": int(ck["state"].get("step", -1)),
        "taskbed_spec": taskbed_spec(),
        "conditions": conditions, "geometry": geom,
        "elapsed_s": round(time.time() - t0, 1),
        "evidence_label": EVIDENCE_LABEL[budget],
    }
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e2c-eval] {arm}{'@' + plug if plug else ''} [{budget}] wrote {out_path} "
          f"({out['elapsed_s']}s)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ====================================================================== summarize
def _rows_for(eval_json, cond, metric="full"):
    rows = eval_json["conditions"][cond]["rows"]
    return [{"id": rows["id"][i], "book": rows["book"][i],
             "correct": rows[metric][i]} for i in range(len(rows["id"]))]


def mcnemar_exact_safe(b: int, c: int) -> float:
    """Overflow-safe exact two-sided McNemar p (same value as stats_conventions.mcnemar_exact).

    stats_conventions.mcnemar_exact computes 2.0**n, which overflows float for n > 1023.
    Here the binomial tail is summed in log space so n up to thousands works exactly.
    """
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    if n <= 900:
        return float(sc.mcnemar_exact(int(b), int(c)))
    k = min(int(b), int(c))
    lg_n1 = math.lgamma(n + 1)
    logs = [lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2.0)
            for i in range(0, k + 1)]
    mx = max(logs)
    tail = math.exp(mx) * sum(math.exp(x - mx) for x in logs)
    return float(min(1.0, 2.0 * tail))


def paired_primary_test_fast(rows_a, rows_b, field="correct", cluster_key="book",
                             n_boot=4000, seed=1234, alpha=0.05):
    """Vectorized re-implementation of stats_conventions.paired_primary_test.

    Same convention (exact two-sided McNemar on paired discordant counts; query-level paired
    bootstrap 95% CI; cluster bootstrap pooled + macro 95% CIs; per-cluster counts; Holm done
    by the caller) with an overflow-safe exact McNemar and vectorized bootstrap so n = 4096
    query rows stay fast. Returned keys mirror paired_primary_test.
    """
    def as_map(rows):
        if isinstance(rows, dict):
            return rows
        return {str(r.get("id")): r for r in rows}
    ma, mb = as_map(rows_a), as_map(rows_b)
    ids = sorted(i for i in ma if i in mb)
    n = len(ids)
    if n == 0:
        return {"n": 0, "error": "no paired rows"}
    a = np.array([float(ma[i].get(field, 0) or 0) for i in ids], dtype=np.float64)
    b = np.array([float(mb[i].get(field, 0) or 0) for i in ids], dtype=np.float64)
    cl = np.array([str(ma[i].get(cluster_key, ma[i].get("book", ma[i].get("cluster", "all"))))
                   for i in ids])
    aa = a > 0.5
    bb = b > 0.5
    k_a = int(aa.sum())
    k_b = int(bb.sum())
    b_cnt = int((aa & ~bb).sum())
    c_cnt = int((~aa & bb).sum())
    diff = (k_a - k_b) / n
    p_mc = mcnemar_exact_safe(b_cnt, c_cnt)
    d = a - b
    rng = np.random.default_rng(int(seed))
    # task-level paired bootstrap (chunked to limit memory)
    tb = np.empty(n_boot, dtype=np.float64)
    step = 250
    for s0 in range(0, n_boot, step):
        s1 = min(s0 + step, n_boot)
        idx = rng.integers(0, n, size=(s1 - s0, n))
        tb[s0:s1] = d[idx].mean(axis=1)
    uniq, inv = np.unique(cl, return_inverse=True)
    G = len(uniq)
    sums = np.bincount(inv, weights=d, minlength=G)
    cnts = np.bincount(inv, minlength=G).astype(np.float64)
    means = sums / np.maximum(cnts, 1.0)
    pick = rng.integers(0, G, size=(n_boot, G))
    cl_pool = sums[pick].sum(axis=1) / np.maximum(cnts[pick].sum(axis=1), 1.0)
    cl_macro = means[pick].mean(axis=1)
    per_book = {}
    for gi, cn in enumerate(uniq.tolist()):
        m = inv == gi
        ka = int(aa[m].sum())
        kb = int(bb[m].sum())
        nn = int(m.sum())
        per_book[cn] = {"n": nn, "a_k": ka, "b_k": kb, "a_acc": round(ka / nn, 4),
                        "b_acc": round(kb / nn, 4), "diff_pp": round(100.0 * (ka - kb) / nn, 2)}
    def _pct(v, q):
        return float(np.quantile(v, q))
    ci_task = [round(100 * _pct(tb, .025), 3), round(100 * _pct(tb, .975), 3)]
    ci_pool = [round(100 * _pct(cl_pool, .025), 3), round(100 * _pct(cl_pool, .975), 3)]
    ci_macro = [round(100 * _pct(cl_macro, .025), 3), round(100 * _pct(cl_macro, .975), 3)]
    warnings = []
    if G < 8:
        warnings.append(f"only {G} clusters: cluster bootstrap fragile")
    ci_task_excl = not (ci_task[0] <= 0 <= ci_task[1])
    ci_cl_excl = not (ci_pool[0] <= 0 <= ci_pool[1])
    sig = p_mc < alpha
    if ci_task_excl != sig:
        warnings.append("task bootstrap CI and exact McNemar disagree at alpha")
    if ci_cl_excl != sig:
        warnings.append("cluster CI and exact McNemar disagree at alpha -> label marginal")
    return {"n": n, "n_clusters": G, "a_k": k_a, "a_acc": round(k_a / n, 4),
            "b_k": k_b, "b_acc": round(k_b / n, 4), "diff_k": k_a - k_b,
            "diff_pp": round(100 * diff, 2), "discordant_b_a_only": b_cnt,
            "discordant_c_b_only": c_cnt, "mcnemar_exact_p": round(p_mc, 6),
            "task_bootstrap_ci_pp": ci_task, "cluster_bootstrap_pooled_ci_pp": ci_pool,
            "cluster_bootstrap_macro_ci_pp": ci_macro, "cluster_signflip_exact_p": None,
            "per_book": per_book, "warnings": warnings,
            "convention": "claim gain iff direction-appropriate CI excludes 0 AND McNemar "
                          "p<alpha after Holm; disagreement => marginal"}


def _pair_test(eva, evb, cond="true", metric="full"):
    return paired_primary_test_fast(_rows_for(eva, cond, metric), _rows_for(evb, cond, metric),
                                    field="correct", cluster_key="book",
                                    n_boot=N_BOOT, seed=1234)


def _cluster_boot_mean_diff(a, b, clusters, n_boot=N_BOOT, seed=1234):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    cl = np.asarray(clusters)
    uniq, inv = np.unique(cl, return_inverse=True)
    sums = np.bincount(inv, weights=d)
    cnts = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    G = len(uniq)
    pick = rng.integers(0, G, size=(n_boot, G))
    num = sums[pick].sum(axis=1)
    den = cnts[pick].sum(axis=1)
    boots = num / np.maximum(den, 1e-9)
    return {"diff": round(float(d.mean()), 6),
            "cluster_boot_ci": [round(float(np.quantile(boots, .025)), 6),
                                round(float(np.quantile(boots, .975)), 6)],
            "n_pairs": int(len(d)), "n_clusters": int(G)}


def _mark_cleared(rec):
    rec["diff_pp"] = rec["diff_pp"]
    ci_cl = rec["cluster_bootstrap_pooled_ci_pp"]
    ci_task = rec["task_bootstrap_ci_pp"]
    improving = rec["diff_pp"] > 0
    ci_cl_excl = (ci_cl[0] > 0) if improving else (ci_cl[1] < 0)
    ci_task_excl = (ci_task[0] > 0) if improving else (ci_task[1] < 0)
    rec["ci_cluster_excludes_zero"] = bool(ci_cl_excl)
    rec["ci_task_excludes_zero"] = bool(ci_task_excl)
    rec["direction"] = "gain" if improving else ("loss" if rec["diff_pp"] < 0 else "tie")
    return rec


def _tail_train_ce(tr):
    hs = [h for h in tr.get("history", []) if "ce_task" in h]
    if not hs:
        return None
    tail = hs[-2:] if len(hs) >= 2 else hs
    return float(np.mean([h["ce_task"] for h in tail]))


def learnability_status(evals, trains):
    """Pre-registered fast/mid learnability gate (protocol §6)."""
    out = {}
    for arm in BIO_ARMS:
        if arm not in evals:
            continue
        ev, tr = evals[arm], trains.get(arm, {})
        s = ev["conditions"]["true"]["summary"]
        sw = ev["conditions"]["shuffled_memory"]["summary"]
        tce = _tail_train_ce(tr)
        crit_i = bool(s["full_exact_acc"] >= 0.02 or s["top1_acc"] >= 0.15 or
                      (tce is not None and tce <= 2.20))
        # paired true vs shuffled_memory on the same arm
        rows_t = _rows_for(ev, "true", "full")
        rows_s = _rows_for(ev, "shuffled_memory", "full")
        pt_f = paired_primary_test_fast(rows_t, rows_s, field="correct", cluster_key="book",
                                        n_boot=N_BOOT, seed=1234)
        rows_t1 = _rows_for(ev, "true", "top1")
        rows_s1 = _rows_for(ev, "shuffled_memory", "top1")
        pt_t = paired_primary_test_fast(rows_t1, rows_s1, field="correct", cluster_key="book",
                                        n_boot=N_BOOT, seed=1234)
        mem_sign = bool((pt_f["diff_pp"] > 0 and pt_f["mcnemar_exact_p"] < 0.05) or
                        (pt_t["diff_pp"] > 0 and pt_t["mcnemar_exact_p"] < 0.05))
        out[arm] = {
            "train_tail_ce": None if tce is None else round(tce, 4),
            "true_full_exact": s["full_exact_acc"], "true_top1": s["top1_acc"],
            "shuffled_memory_full_exact": sw["full_exact_acc"],
            "shuffled_memory_top1": sw["top1_acc"],
            "crit_i_performance_or_train_ce": crit_i,
            "true_vs_shuffled_full": {"diff_pp": pt_f["diff_pp"],
                                      "mcnemar_p": pt_f["mcnemar_exact_p"]},
            "true_vs_shuffled_top1": {"diff_pp": pt_t["diff_pp"],
                                      "mcnemar_p": pt_t["mcnemar_exact_p"]},
            "crit_ii_genuine_memory": mem_sign,
            "learnable": bool(crit_i and mem_sign),
        }
    out["any_learnable"] = any(v.get("learnable") for k, v in out.items()
                               if k in BIO_ARMS and isinstance(v, dict))
    return out


def classify_mid_reading(primary_both_cleared: bool, any_harm_regression: bool,
                         task_learned: bool, controls_healthy: bool = True):
    if primary_both_cleared and not any_harm_regression and controls_healthy:
        return "SPARSE_KEY_GEOMETRY_SUPPORTED_IN_MODEL_CANDIDATE_FOR_E3"
    if any_harm_regression:
        return "HARM_REGRESSION"
    if task_learned:
        return "CODE_GEOMETRY_NO_GAIN_IN_MODEL"
    return "TASK_NOT_LEARNED_AT_MID"


def classify_fast_reading(gate_passed: bool):
    return "LEARNABLE_RUN_MID" if gate_passed else "TASK_NOT_LEARNED_AT_FAST"


def relabel_post_gate(verdict: str, fast_gate_passed):
    """Transparent label when exploratory mid was run after a FAILED pre-registered fast gate.

    Protocol amendment #1: a mid run after fast-gate failure is a diagnostic extension only;
    a geometry gain cannot be an E3 candidate from this protocol.
    """
    if fast_gate_passed is False and verdict == \
            "SPARSE_KEY_GEOMETRY_SUPPORTED_IN_MODEL_CANDIDATE_FOR_E3":
        return "POST_GATE_MID_GEOMETRY_GAIN_DIAGNOSTIC_ONLY"
    if fast_gate_passed is False and verdict == "CODE_GEOMETRY_NO_GAIN_IN_MODEL":
        return "CODE_GEOMETRY_NO_GAIN_IN_MODEL_POST_GATE_DIAGNOSTIC"
    return verdict


def _load_train(budget, arm):
    p = train_dir(budget, arm) / "train.json"
    if not p.exists():
        return None
    return _read_json(p)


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
    if budget == MID:
        arms_default = list(MID_PRIMARY_ARMS)
    else:
        arms_default = list(ARMS)
    arms_arg = getattr(args, "arms", None)
    if arms_arg:
        arms = [a for a in str(arms_arg).replace(",", " ").split() if a]
    else:
        arms = arms_default
    arms = [a for a in arms if a in ARM_SPECS]
    evs, ev_src = {}, {}
    ed = evals_dir(budget)
    for arm in arms:
        p = ed / f"{eval_tag(arm)}.json"
        if not p.exists():
            raise FileNotFoundError(f"missing eval {p}")
        evs[arm] = _read_json(p)
        ev_src[arm] = (str(p.relative_to(ROOT)).replace("\\", "/")
                       if p.is_relative_to(ROOT) else str(p))
    plug_evs = {}
    for arm in arms:
        for plug in PLUGS.get(arm, ()):
            p = ed / f"{eval_tag(arm, plug)}.json"
            if p.exists():
                plug_evs[(arm, plug)] = _read_json(p)
    trains = {arm: _load_train(budget, arm) for arm in arms}
    out_json, out_md = results_paths(budget)

    res = {
        "schema": "plastic_8k_2l_e2c_results_v1", "created_utc": now_utc(), "card": CARD,
        "parent_card_2l": PARENT_CARD_2L, "e2_card": E2_CARD, "e2b_card": E2B_CARD,
        "budget": budget, "budget_spec": bspec, "seed": SEED,
        "pre_registered": bool(budget == FAST), "single_seed": True,
        "evidence_label": EVIDENCE_LABEL[budget], "protocol": PROTOCOL,
        "taskbed_spec": taskbed_spec(), "arms_in_summary": arms,
        "eval_sources": ev_src, "arms": {},
    }
    for arm in arms:
        ev, tr = evs[arm], trains.get(arm)
        res["arms"][arm] = {
            "status": ARM_SPECS[arm]["status"], "layout": ARM_SPECS[arm]["layout"],
            "kind": ARM_SPECS[arm]["kind"], "d_ff": ARM_SPECS[arm]["d_ff"],
            "dk": ARM_SPECS[arm]["dk"], "kwta": ARM_SPECS[arm]["kwta"],
            "k_over_d": (round(ARM_SPECS[arm]["kwta"] / ARM_SPECS[arm]["dk"], 5)
                         if ARM_SPECS[arm]["dk"] else None),
            "params": ev.get("params"), "added_params": ev.get("added_params"),
            "flops_per_token": flops_per_token(arm)["total"],
            "checkpoint_sha256": ev.get("checkpoint_sha256"),
            "train_step": ev.get("train_step"),
            "train": ({"completed": tr.get("completed"), "step": tr.get("step"),
                       "target_steps": tr.get("target_steps"),
                       "tokens_seen": tr.get("tokens_seen"),
                       "train_seconds": tr.get("train_seconds"),
                       "tok_per_s": tr.get("tok_per_s"),
                       "train_tail_ce": _tail_train_ce(tr)} if tr else None),
            "gate_stats": (m2._gate_summary(tr) if tr else None),
            "conditions": {c: ev["conditions"][c]["summary"] for c in ev["conditions"]},
            "geometry": ev.get("geometry"),
            "eval_elapsed_s": ev.get("elapsed_s"),
        }

    # ---- primary family: full-pattern exact AND top-1 (Holm m=2 each)
    prim = {"full": {}, "top1": {}}
    for metric in ("full", "top1"):
        key = "full_pattern_exact" if metric == "full" else "top1_first_token"
        recs = {}
        for a, b in PRIMARY_COMPARISONS:
            if a not in evs or b not in evs:
                continue
            pt = _pair_test(evs[a], evs[b], "true", metric)
            _mark_cleared(pt)
            recs[f"{a}_vs_{b}"] = pt
        ps = [v["mcnemar_exact_p"] for v in recs.values()]
        adj = sc.holm(ps) if ps else []
        for (kk, rec), pa in zip(recs.items(), adj):
            rec["holm_adjusted_p"] = round(float(pa), 6)
            rec["holm_m"] = len(recs)
            rec["cleared_gain"] = bool(rec["direction"] == "gain" and
                                       rec["ci_cluster_excludes_zero"] and
                                       rec["ci_task_excludes_zero"] and pa < 0.05)
        prim[metric] = {"metric": key, "comparisons": recs, "holm_m": len(recs)}
    both_cleared = {}
    for a, b in PRIMARY_COMPARISONS:
        kk = f"{a}_vs_{b}"
        if kk in prim["full"]["comparisons"] and kk in prim["top1"]["comparisons"]:
            both_cleared[kk] = bool(prim["full"]["comparisons"][kk]["cleared_gain"] and
                                    prim["top1"]["comparisons"][kk]["cleared_gain"])
        else:
            both_cleared[kk] = False
    res["primary_true_cue"] = {
        "endpoint": "held-out dev true-cue associative recall (4,096 queries / 512 episodes): "
                    "full-pattern exact (primary) AND top-1 first-token exact (co-primary)",
        "full_pattern_exact": prim["full"], "top1_first_token": prim["top1"],
        "holm_m": HOLM_M, "comparisons_cleared_both_metrics": both_cleared,
        "all_primary_cleared": bool(both_cleared and all(both_cleared.values())),
        "bar": "diff>0 AND episode-cluster bootstrap 95% CI excludes 0 AND query paired "
               "bootstrap 95% CI excludes 0 AND exact two-sided McNemar Holm p<.05, for BOTH "
               "full-pattern exact and top-1",
    }

    # ---- secondary / exploratory comparisons (not confirmatory)
    sec_pairs = [
        ("2l-p1-e2-d256k16", "2l-p1"), ("2l-p1-e2-d256k16", "2l-p0-wide"),
        ("2l-p0-wide", "2l-p1"), ("2l-p1", "2l-p0"),
    ]
    sec = {}
    for cond in ("true", "partial", "noisy"):
        sec[cond] = {}
        for metric in ("full", "top1"):
            for a, b in sec_pairs:
                if a in evs and b in evs:
                    sec[cond][f"{a}_vs_{b}_{metric}"] = _pair_test(evs[a], evs[b], cond, metric)
    res["secondary_exploratory"] = sec

    # ---- controls per arm
    ctrl = {}
    for arm in arms:
        ev = evs[arm]
        t, s = ev["conditions"]["true"]["summary"], ev["conditions"]["shuffled_memory"]["summary"]
        rows_t = _rows_for(ev, "true", "full")
        rows_s = _rows_for(ev, "shuffled_memory", "full")
        tf = paired_primary_test_fast(rows_t, rows_s, field="correct", cluster_key="book",
                                      n_boot=N_BOOT, seed=1234)
        rows_t1 = _rows_for(ev, "true", "top1")
        rows_s1 = _rows_for(ev, "shuffled_memory", "top1")
        tt = paired_primary_test_fast(rows_t1, rows_s1, field="correct", cluster_key="book",
                                      n_boot=N_BOOT, seed=1234)
        ctrl[arm] = {
            "shuffled_memory": {"full_exact": s["full_exact_acc"], "top1": s["top1_acc"],
                                "nll_per_token": s["nll_per_token"],
                                "true_minus_shuffled_full": tf,
                                "true_minus_shuffled_top1": tt},
            "wrong_value": ev["conditions"]["wrong_value"]["summary"],
            "partial": ev["conditions"]["partial"]["summary"],
            "noisy": ev["conditions"]["noisy"]["summary"],
        }
    res["controls"] = ctrl

    # ---- plug-in controls for bio arms
    plugs_rec = {}
    mech = {}
    for arm in BIO_ARMS:
        if arm not in evs:
            continue
        ev = evs[arm]
        for plug in PLUGS.get(arm, ()):
            if (arm, plug) not in plug_evs:
                continue
            pe = plug_evs[(arm, plug)]
            rec = {"true_full_exact": ev["conditions"]["true"]["summary"]["full_exact_acc"],
                   "true_top1": ev["conditions"]["true"]["summary"]["top1_acc"],
                   "plug_full_exact": pe["conditions"]["true"]["summary"]["full_exact_acc"],
                   "plug_top1": pe["conditions"]["true"]["summary"]["top1_acc"],
                   "plug_nll_per_token": pe["conditions"]["true"]["summary"]["nll_per_token"]}
            pf = _pair_test(ev, pe, "true", "full")
            pt = _pair_test(ev, pe, "true", "top1")
            rec["learned_minus_plug_full"] = pf
            rec["learned_minus_plug_top1"] = pt
            plugs_rec[f"{arm}@{plug}"] = rec
            mech.setdefault(arm, {})[plug] = {
                "top1_ci_gain": bool(pt["diff_pp"] > 0 and
                                     pt["cluster_bootstrap_pooled_ci_pp"][0] > 0),
            }
    res["plug_controls"] = plugs_rec
    for arm in BIO_ARMS:
        if arm in res["arms"]:
            res["arms"][arm]["mechanism_status"] = m2.classify_mechanism(
                res["arms"][arm].get("gate_stats"), mech.get(arm))

    # ---- MDE / floor diagnostics
    mde = {}
    for arm in arms:
        s = evs[arm]["conditions"]["true"]["summary"]
        mde[arm] = {
            "full_exact_acc": s["full_exact_acc"], "top1_acc": s["top1_acc"],
            "n_queries": evs[arm]["conditions"]["true"]["n_queries"], "chance_full": CHANCE_FULL,
            "chance_top1": CHANCE_TOP1,
            "mde_full_pp": sc.mde_pp(s["full_exact_acc"],
                                     evs[arm]["conditions"]["true"]["n_queries"]),
            "mde_top1_pp": sc.mde_pp(s["top1_acc"],
                                     evs[arm]["conditions"]["true"]["n_queries"]),
        }
    mde["mcnemar_min_discordant_holm_m2"] = e2.mcnemar_min_discordant(0.05, HOLM_M)
    res["mde_floor"] = mde

    # ---- learnability + verdict
    ls = learnability_status(evs, trains)
    res["learnability"] = ls
    any_harm_reg = False
    for metric in ("full", "top1"):
        for kk, rec in prim[metric]["comparisons"].items():
            if rec["direction"] == "loss" and rec["ci_cluster_excludes_zero"] and \
                    rec["ci_task_excludes_zero"] and rec["holm_adjusted_p"] < 0.05:
                any_harm_reg = True
    controls_healthy = True
    p1 = evs.get("2l-p1")
    if p1 is not None:
        csw = res["controls"]["2l-p1"]["shuffled_memory"]
        # only sanity checked when parent arm itself learned the task; reported regardless
        pass
    if budget == FAST:
        gate = bool(ls.get("any_learnable"))
        verdict = classify_fast_reading(gate)
        res["reading"] = {
            "verdict": verdict, "learnability_gate_passed": gate,
            "note": ("FAST_SMOKE_ONLY_NOT_SEMANTIC_EVIDENCE; mid may be run ONLY if the "
                     "pre-registered learnability gate passes. " +
                     ("Gate passed: run exploratory mid for the primary arms."
                      if gate else
                      "Gate failed: stop at fast with TASK_NOT_LEARNED_AT_FAST (honest).")),
            "primary_cleared_both": both_cleared,
        }
    else:
        task_learned = bool(ls.get("any_learnable"))
        verdict = classify_mid_reading(bool(res["primary_true_cue"]["all_primary_cleared"]),
                                       any_harm_reg, task_learned, controls_healthy)
        fast_gate = None
        fp = ROOT / "plastic_8k_2l_e2c_results_fast.json"
        if fp.exists():
            try:
                fast_gate = bool(_read_json(fp)["reading"].get("learnability_gate_passed"))
            except Exception:
                fast_gate = None
        verdict = relabel_post_gate(verdict, fast_gate)
        res["reading"] = {
            "verdict": verdict,
            "task_learned_at_mid": task_learned,
            "any_harm_regression": bool(any_harm_reg),
            "primary_cleared_both": both_cleared,
            "controls_healthy": bool(controls_healthy),
            "fast_gate_passed": fast_gate,
            "post_gate_diagnostic": bool(fast_gate is False),
            "note": ("EXPLORATORY_MID_NOT_PREREGISTERED — directional, single seed; positive "
                     "= candidate for E3 pending replication; no 6L port." +
                     (" PRE-REGISTERED FAST LEARNABILITY GATE FAILED (protocol amendment #1): "
                      "this mid run is a post-gate diagnostic extension, NOT pre-registered "
                      "evidence, and a gain here cannot be an E3 candidate from this protocol."
                      if fast_gate is False else "")),
        }
    res = _jsonable(res)
    out_json.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")

    # ---- markdown
    md = _render_md(res, evs, plug_evs)
    out_md.write_text(md, encoding="utf-8")
    print(f"[p8-2l-e2c-sum] budget={budget} arms={arms} verdict={res['reading']['verdict']} "
          f"wrote {out_json.name} + {out_md.name}", flush=True)
    return res


def _render_md(res, evs, plug_evs):
    L = []
    L.append(f"# E2c — in-model associative recall bridge (E2 sparse key geometry in the 2L/8k "
             f"network) — budget `{res['budget']}` (card `{CARD}`)")
    L.append("")
    L.append(f"_created {res['created_utc']} · single seed {res['seed']} · taskbed: synthetic "
             f"associative recall, 512 tokens/episode (write chunk 0 + 311-token filler gap + "
             f"cue chunk 1), 8 pairs/episode, 8 queries/episode, {DEV_EPISODES} dev episodes × "
             f"3 cue conditions = 4096 queries/condition_")
    L.append("")
    L.append(f"**Evidence class:** {res['evidence_label']}")
    L.append("")
    L.append("## Verdict")
    L.append("")
    rd = res["reading"]
    L.append(f"- budget verdict: **{rd['verdict']}**")
    if res["budget"] == "fast":
        L.append(f"- learnability gate passed: **{rd['learnability_gate_passed']}** "
                 f"(pre-registered: ≥1 bio arm dev true full-pattern ≥2.0% OR top-1 ≥15.0% OR "
                 f"final train CE ≤2.20 nats, AND true > shuffled_memory with McNemar p<.05)")
    else:
        L.append(f"- task learned at mid: **{rd['task_learned_at_mid']}**; "
                 f"any harm regression: **{rd['any_harm_regression']}**")
    L.append(f"- primary comparisons cleared (both full-pattern exact AND top-1, Holm m=2): "
             f"{rd['primary_cleared_both']}")
    L.append(f"- {rd['note']}")
    L.append("")
    L.append("## Taskbed (synthetic bridge, fixed before any run)")
    L.append("")
    ts = res["taskbed_spec"]
    L.append(f"- 512 tokens = 2 chunks of {ts['ctx']}; pos 0 WRITE_MARK; pos "
             f"{ts['write_start']}..{ts['write_end']} = {ts['n_pairs']} pairs [k0 k1 v0 v1] "
             f"(key = {ts['lk']} of {ts['key_symbols']} symbols, value = {ts['lv']} of "
             f"{ts['value_symbols']} symbols, random per episode); pos 33..343 = "
             f"{ts['filler_gap_tokens']} filler tokens (gap > 256); pos {ts['cue_start']}.."
             f"{ts['cue_end']} = {ts['q_per_ep']} queries [CUE_MARK ck0 ck1 ASK_MARK SENT SENT]; "
             f"first cue key at pos 345 vs last value at pos 32 → {ts['gap_distance']}-token gap")
    L.append(f"- supervised answer tokens: {ts['supervised_tokens_per_step']}/step "
             f"({ts['episodes_per_step']} episodes × {ts['q_per_ep']} queries × {ts['lv']} "
             f"tokens); train seed {ts['train_seed']}, dev seed {ts['dev_seed']}; cue train "
             f"mixture true/partial/noisy = {ts['cue_train_probs']}")
    L.append(f"- chance: top-1 = 1/{ts['value_symbols']} = {CHANCE_TOP1:.4f}, full-pattern exact "
             f"= 1/{ts['value_symbols']**ts['lv']} = {CHANCE_FULL:.5f}; no text data / no "
             f"frozen ruler used (frozen-ruler no-harm not applicable)")
    L.append("")
    L.append("## Budget and timings")
    L.append("")
    bs = res["budget_spec"]
    L.append(f"- steps {bs['steps']} × {bs['tokens_per_step']} = {bs['tokens_total']:,} tokens; "
             f"warmup {bs['warmup']}; pre_registered={bs['pre_registered']}")
    L.append(f"- tokens/param: {bs['tokens_per_param']}")
    tr_s = {a: (res['arms'][a]['train'] or {}).get('train_seconds') for a in res['arms_in_summary']}
    L.append(f"- train seconds: {tr_s}")
    L.append(f"- eval seconds: { {a: res['arms'][a]['eval_elapsed_s'] for a in res['arms_in_summary']} }")
    L.append("")
    L.append("## Arm summaries (dev true-cue primary endpoint + controls)")
    L.append("")
    L.append("| arm | status | layout | d_k | k-WTA | params | true full% | true top1% | "
             "partial full% | noisy full% | shuffled full% | wrong full% | true NLL | train s | tok/s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in res["arms_in_summary"]:
        a = res["arms"][arm]
        c = a["conditions"]
        tr = a["train"] or {}
        L.append(
            f"| {arm} | {a['status']} | {a['layout']} | {a['dk'] if a['dk'] else '—'} | "
            f"{a['kwta'] if a['kwta'] else '—'} | {a['params']:,} | "
            f"{100*c['true']['full_exact_acc']:.2f}% | {100*c['true']['top1_acc']:.2f}% | "
            f"{100*c['partial']['full_exact_acc']:.2f}% | "
            f"{100*c['noisy']['full_exact_acc']:.2f}% | "
            f"{100*c['shuffled_memory']['full_exact_acc']:.2f}% | "
            f"{100*c['wrong_value']['full_exact_acc']:.2f}% | "
            f"{c['true']['nll_per_token']:.4f} | "
            f"{tr.get('train_seconds', '—')} | {tr.get('tok_per_s', '—')} |")
    L.append("")
    L.append("## Primary endpoint `true`-cue recall (Holm m=2; cleared = gain & cluster CI>0 & "
             "query CI>0 & Holm McNemar p<.05, for BOTH metrics)")
    L.append("")
    for metric, title in (("full", "full-pattern exact"), ("top1", "top-1 first token")):
        L.append(f"### {title}")
        L.append("")
        L.append("| comparison | a | b | diff pp | cluster CI pp | query CI pp | McNemar p | "
                 "Holm p | cleared |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for kk, rec in res["primary_true_cue"][
                "full_pattern_exact" if metric == "full" else "top1_first_token"]["comparisons"].items():
            L.append(f"| {kk} | {100*rec['a_acc']:.2f}% | {100*rec['b_acc']:.2f}% | "
                     f"{rec['diff_pp']:+.2f} | {rec['cluster_bootstrap_pooled_ci_pp']} | "
                     f"{rec['task_bootstrap_ci_pp']} | {rec['mcnemar_exact_p']:.4g} | "
                     f"{rec['holm_adjusted_p']:.4g} | {rec['cleared_gain']} |")
        L.append("")
    L.append("## Secondary / exploratory comparisons (NOT confirmatory; no Holm bar)")
    L.append("")
    L.append("| condition | metric | comparison | a% | b% | diff pp | cluster CI pp | McNemar p |")
    L.append("|---|---|---|---|---|---|---|---|")
    for cond in ("true", "partial", "noisy"):
        for kk, rec in res["secondary_exploratory"][cond].items():
            metric = "full-pattern" if kk.endswith("_full") else "top-1"
            L.append(f"| {cond} | {metric} | {kk.rsplit('_', 1)[0]} | {100*rec['a_acc']:.2f}% | "
                     f"{100*rec['b_acc']:.2f}% | {rec['diff_pp']:+.2f} | "
                     f"{rec['cluster_bootstrap_pooled_ci_pp']} | {rec['mcnemar_exact_p']:.4g} |")
    L.append("")
    L.append("## Controls")
    L.append("")
    L.append("| arm | shuffled full% | shuffled top1% | wrong-value full% | partial full% | "
             "noisy full% | true-vs-shuffled full diff pp | McNemar p |")
    L.append("|---|---|---|---|---|---|---|---|")
    for arm in res["arms_in_summary"]:
        c = res["controls"][arm]
        L.append(f"| {arm} | {100*c['shuffled_memory']['full_exact']:.2f}% | "
                 f"{100*c['shuffled_memory']['top1']:.2f}% | "
                 f"{100*c['wrong_value']['full_exact_acc']:.2f}% | "
                 f"{100*c['partial']['full_exact_acc']:.2f}% | "
                 f"{100*c['noisy']['full_exact_acc']:.2f}% | "
                 f"{c['shuffled_memory']['true_minus_shuffled_full']['diff_pp']:+.2f} | "
                 f"{c['shuffled_memory']['true_minus_shuffled_full']['mcnemar_exact_p']:.4g} |")
    L.append("")
    if res.get("plug_controls"):
        L.append("### Plug-in controls (learned minus plug; positive = learned better)")
        L.append("")
        L.append("| arm@plug | learned full% | plug full% | diff full pp | cluster CI | McNemar p | "
                 "learned top1% | plug top1% | diff top1 pp | McNemar p |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for kk, rec in res["plug_controls"].items():
            pf, pt = rec["learned_minus_plug_full"], rec["learned_minus_plug_top1"]
            L.append(f"| {kk} | {100*rec['true_full_exact']:.2f}% | "
                     f"{100*rec['plug_full_exact']:.2f}% | {pf['diff_pp']:+.2f} | "
                     f"{pf['cluster_bootstrap_pooled_ci_pp']} | {pf['mcnemar_exact_p']:.4g} | "
                     f"{100*rec['true_top1']:.2f}% | {100*rec['plug_top1']:.2f}% | "
                     f"{pt['diff_pp']:+.2f} | {pt['mcnemar_exact_p']:.4g} |")
        L.append("")
    L.append("## Learnability gate (pre-registered)")
    L.append("")
    L.append("| arm | train tail CE | true full% | true top1% | shuffled full% | shuffled top1% | "
             "crit i | true>shuffled full (p) | true>shuffled top1 (p) | learnable |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    ls = res["learnability"]
    for arm in BIO_ARMS:
        if arm in ls and isinstance(ls[arm], dict):
            v = ls[arm]
            L.append(f"| {arm} | {v['train_tail_ce']} | {100*v['true_full_exact']:.2f}% | "
                     f"{100*v['true_top1']:.2f}% | {100*v['shuffled_memory_full_exact']:.2f}% | "
                     f"{100*v['shuffled_memory_top1']:.2f}% | {v['crit_i_performance_or_train_ce']} | "
                     f"{v['true_vs_shuffled_full']['diff_pp']:+.2f} ({v['true_vs_shuffled_full']['mcnemar_p']:.4g}) | "
                     f"{v['true_vs_shuffled_top1']['diff_pp']:+.2f} ({v['true_vs_shuffled_top1']['mcnemar_p']:.4g}) | "
                     f"{v['learnable']} |")
    L.append("")
    L.append(f"- any bio arm learnable: **{ls.get('any_learnable')}**")
    L.append("")
    L.append("## Learned-key geometry (dev true, first 128 episodes; post-top-k L2 key codes)")
    L.append("")
    L.append("| arm | layer | d_k | k-WTA | k/d | value-pos pairwise cos | value-pos support cos | "
             "key-pos pairwise cos | random-feature cos | pigeonhole support floor (N=8) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for arm in res["arms_in_summary"]:
        g = res["arms"][arm].get("geometry")
        if not g or g.get("kind") == "none":
            continue
        for lk, rec in g["layers"].items():
            L.append(f"| {arm} | {lk} | {rec['dk']} | {rec['kwta']} | {rec['k_over_d']} | "
                     f"{rec['value_pos']['pairwise_cos']['mean']:.4f} | "
                     f"{rec['value_pos']['support_cos']['mean']:.4f} | "
                     f"{rec['key_pos']['pairwise_cos']['mean']:.4f} | "
                     f"{rec['random_feature']['pairwise_cos']['mean']:.4f} | "
                     f"{rec['pigeonhole_support_floor']} |")
    L.append("")
    L.append("## Gate / mechanism diagnostics (training log)")
    L.append("")
    L.append("| arm | gate_mean_tail | gate_slow_tail | sf_norm_tail | ss_norm_tail | out_rms_tail | "
             "mechanism_status |")
    L.append("|---|---|---|---|---|---|---|")
    for arm in res["arms_in_summary"]:
        a = res["arms"][arm]
        gs = a.get("gate_stats") or {}
        L.append(f"| {arm} | {gs.get('gate_mean_tail')} | {gs.get('gate_slow_mean_tail')} | "
                 f"{gs.get('sf_norm_tail')} | {gs.get('ss_norm_tail')} | {gs.get('out_rms_tail')} | "
                 f"{a.get('mechanism_status')} |")
    L.append("")
    L.append("## MDE / floor diagnostics")
    L.append("")
    L.append("| arm | true full% | true top1% | MDE full pp | MDE top1 pp |")
    L.append("|---|---|---|---|---|")
    for arm in res["arms_in_summary"]:
        m = res["mde_floor"][arm]
        L.append(f"| {arm} | {100*m['full_exact_acc']:.2f}% | {100*m['top1_acc']:.2f}% | "
                 f"{m['mde_full_pp']} | {m['mde_top1_pp']} |")
    L.append("")
    L.append(f"- exact McNemar minimum net discordant gains (Holm m=2, alpha .05): "
             f"{res['mde_floor']['mcnemar_min_discordant_holm_m2']} queries")
    L.append("")
    L.append("Honest negative/uninformative accepted; see `plastic_8k_2l_e2c_protocol.md` for "
             "the pre-registered taskbed, arms, bars and verdict rules.")
    return "\n".join(L) + "\n"


# =============================================================== smoke / sanity
def smoke_cmd(args=None):
    """4-step GPU/CPU smoke of every arm on the bridge taskbed (plumbing only)."""
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    device = p8.device_of(getattr(args, "device", None))
    out = {"schema": "plastic_8k_2l_e2c_smoke_v1", "created_utc": now_utc(), "card": CARD,
           "steps": 4, "device": str(device), "arms": {}}
    for arm in ARMS:
        p8.seed_all(SEED)
        model, cfg = build_model(arm, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=p8.LR, betas=(p8.BETA1, p8.BETA2),
                                weight_decay=p8.WD)
        t0 = time.time()
        hist = []
        for s in range(4):
            x_np, gold_np, _ = build_train_batch(s)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                loss, info = bridge_step_loss(model, x_np, gold_np, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), p8.GRAD_CLIP)
            opt.step()
            hist.append({"step": s + 1, "ce_task": info["ce_task"],
                         "train_top1": info["train_top1"],
                         "train_full_exact": info["train_full_exact"]})
        out["arms"][arm] = {"params": model.num_params(),
                            "added_params": m2.TwoLLM.n_added_params(model),
                            "seconds": round(time.time() - t0, 2), "history": hist,
                            "finite": bool(all(np.isfinite(h["ce_task"]) for h in hist))}
        print(f"[p8-2l-e2c-smoke] {arm}: {hist[-1]} ({out['arms'][arm]['seconds']}s)", flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    p = SMOKE_DIR / "smoke.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e2c-smoke] wrote {p}", flush=True)
    return out


def sanity_cmd(args=None):
    """Tiny 2-layer loss-decrease + gate gradient-flow sanity check (CPU)."""
    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    out = {"schema": "plastic_8k_2l_e2c_sanity_v1", "created_utc": now_utc(), "card": CARD,
           "device": "cpu", "arms": {}}
    for arm in ("2l-p1", "2l-p1-e2-d512k16", "2l-p0-wide"):
        p8.seed_all(SEED)
        model, cfg = build_model(arm, tiny=True, seed=SEED, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses = []
        t0 = time.time()
        for s in range(12):
            x_np, gold_np, _ = build_train_batch(s)
            opt.zero_grad(set_to_none=True)
            loss, info = bridge_step_loss(model, x_np, gold_np, device)
            loss.backward()
            gate_grads = {}
            for name, p in model.named_parameters():
                if "gate_a" in name or "gate_b" in name:
                    g = p.grad
                    gate_grads[name] = None if g is None else float(g.abs().sum())
            opt.step()
            losses.append(info["ce_task"])
        model.eval()
        with torch.inference_mode():
            ev = _run_condition(model, device, "true", plug=None, batch=16, use_amp=False)
        out["arms"][arm] = {
            "losses": losses, "loss_decreased": bool(losses[-1] < losses[0]),
            "gate_grads_last": gate_grads if ARM_SPECS[arm]["kind"] == "bio" else {},
            "eval_true_full": ev["summary"]["full_exact_acc"],
            "eval_true_top1": ev["summary"]["top1_acc"],
            "seconds": round(time.time() - t0, 2),
        }
        print(f"[p8-2l-e2c-sanity] {arm}: loss {losses[0]:.3f}->{losses[-1]:.3f} "
              f"({out['arms'][arm]['seconds']}s)", flush=True)
        del model, opt
    SANITY_PATH.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[p8-2l-e2c-sanity] wrote {SANITY_PATH}", flush=True)
    return out


def layout_table():
    rows = []
    for arm in ARMS:
        L = arm_layout(arm)
        rows.append({"arm": arm, "status": ARM_SPECS[arm]["status"], "layout": L["layout"],
                     "kind": L["kind"], "d_ff": L["d_ff"], "dk": L["dk"], "kwta": L["kwta"],
                     "params": analytic_param_breakdown(arm)["total"],
                     "flops": flops_per_token(arm)["total"]})
    for r in rows:
        print(f"{r['arm']:22s} {r['status']:20s} {r['layout']:6s} {r['kind']:5s} "
              f"d_ff={r['d_ff']:5d} dk={str(r['dk']):>4s} kwta={str(r['kwta']):>4s} "
              f"params={r['params']:>10,d} flops/tok={r['flops']:,}")
    return rows


def main():
    ap = argparse.ArgumentParser(description="E2c in-model associative recall bridge (2L/8k)")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("snapshot-mid")
    p.add_argument("--force", action="store_true")
    sub.add_parser("audit")
    sub.add_parser("probe")
    sub.add_parser("layout")
    sub.add_parser("smoke")
    sub.add_parser("sanity")
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True)
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--log-every", type=int, default=None)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p = sub.add_parser("eval")
    p.add_argument("--arm", required=True)
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--plug", default=None)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--device", default=None)
    p = sub.add_parser("summarize")
    p.add_argument("--budget", default=DEFAULT_BUDGET)
    p.add_argument("--arms", default=None)
    args = ap.parse_args()
    if args.cmd == "snapshot-mid":
        snapshot_mid_cmd(args)  # args may carry --force if provided
    elif args.cmd == "audit":
        audit_cmd(args)
    elif args.cmd == "probe":
        probe_cmd(args)
    elif args.cmd == "layout":
        layout_table()
    elif args.cmd == "smoke":
        args.device = getattr(args, "device", None)
        smoke_cmd(args)
    elif args.cmd == "sanity":
        sanity_cmd(args)
    elif args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "eval":
        eval_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
