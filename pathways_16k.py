#!/usr/bin/env python3
"""pathways_16k.py — integrated pathways pilot on the 16k cortex (card t_d4b2ea2b).

Pre-registered protocol: `pathways_16k_protocol.md`.  Rental runbook: `PATHWAYS_RUNBOOK.md`.

First architecture-integrated experiment: the memory/copy readout is trained INSIDE the
continued-training loop of the published 33.69M 16k cortex instead of being bolted on.

Four matched conditions (same merged base init, seed, data order, token budget, eval):
  c0_ntp           plain next-token continued training (matched baseline)
  c1_objective     same weights, mixed objective: NTP + masked-span / in-context-copy
                   episodes mined from train.bin only (blank sentinel, loss on masked span)
  c2_copy          pointer-copy decoder: learned copy distribution over prompt tokens plus
                   a learned gate mixing it with the vocab softmax, trained in-loop
  c3_retro         RETRO-lite: chunk-level retrieval (train-only store, 2 neighbours) fed
                   into small gated cross-attention layers, active in training AND eval
Controls (content-specific): c1_randomspan, c2_shuffled, c3_random, c3_wrongbook,
c3_noretrieval; plus eval-time plug-in controls (c2_copy@gateoff, c2_copy@gate1,
c3_retro@random|wrongbook|none).

Dose: 9,120 steps x 16 windows x 256 tokens = 37,355,520 tokens (= 10.0% of the
373,555,200-token base budget = T3 trigger), identical tokens/step across conditions.

Subcommands:
  windows     deterministic train-only window stream (9,120 x 16) + book-id/frozen checks
  leakage     16-token shingle overlap of the window stream vs frozen v1/v2 books
  episodes    deterministic episode plan (masked-span / in-context-copy, train.bin only)
  store       train-only RETRO chunk store (keys = hashed TF-IDF n-gram index)
  merge-base  merge best.pt + sleep_lora.pt into runs/pathways_16k/merged_base.pt
  verify-base frozen-v1 eval of the merged base (must reproduce published base rows)
  train       train one condition (resumable, capped wall clock per run)
  guard       trainer-val retention check + rollback (delta val NLL <= +0.02)
  eval        frozen-v1 evaluation (4 families) for one condition (+ plug-in controls)
  summarize   merge evals, paired stats (audit two-test convention), bars, results JSON/MD
  smoke       2-step local GPU smoke for one condition (tiny batch)
  sanity      local tiny-scale loss-decrease check (random-init tiny model)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import general_semantics as gs  # noqa: E402
import stats_conventions as sc  # noqa: E402

# ------------------------------------------------------------------ constants
CKPT = ROOT / "runs" / "abl_16k_fullkv_gelu_full" / "best.pt"
LORA = ROOT / "runs" / "abl_16k_fullkv_gelu_full" / "sleep_lora.pt"
TOK_PATH = ROOT / "corpus_v2" / "bpe_16k.json"
TRAIN_BIN = ROOT / "corpus_v2" / "v2_16k" / "train.bin"
VAL_BIN = ROOT / "corpus_v2" / "v2_16k" / "val.bin"
TASKS_PATH = ROOT / "general_semantics_tasks.jsonl"
TASKS_META_PATH = ROOT / "general_semantics_tasks.meta.json"
CORPUS_META = ROOT / "corpus_v2" / "meta.json"
BOUNDARIES = ROOT / "runs" / "metal_16k" / "meta_learning" / "train_boundaries.json"

ART = ROOT / "runs" / "pathways_16k"
MERGED_BASE = ART / "merged_base.pt"
WINDOWS_PATH = ART / "windows.json"
EPISODES_PATH = ART / "episodes.npz"
STORE_PATH = ART / "retro_store.npz"
LEAKAGE_PATH = ART / "leakage.json"
GUARDS = ART / "guards"
EVALS = ART / "evals"
REJECTED = ART / "rejected"
BASE_VAL_PATH = ART / "base_val.json"
SMOKE_DIR = ART / "smoke"

OUT_JSON = ROOT / "pathways_16k_results.json"
OUT_MD = ROOT / "pathways_16k_results.md"

SEED = 20261223
DATA_SEED = 20261223
D_MODEL = 512
VOCAB = 16384
CTX = 256
BATCH = 16
TOKENS_PER_STEP = BATCH * CTX
BASE_BUDGET_TOKENS = 373_555_200
STEPS = 9120                                   # 9120 * 4096 = 37,355,520 = 10.0% of base budget
TOKENS_TOTAL = STEPS * TOKENS_PER_STEP
LR = 3e-5
LR_MIN_FRAC = 0.1
WARMUP = 100
WD = 0.1
BETA1, BETA2 = 0.9, 0.95
GRAD_CLIP = 1.0
ANCHOR = 1e-3
CKPT_EVERY = 400
EPISODE_SLOTS = 4                              # last 4 of the 16 windows/step are episodes
EPISODE_BETA = 0.5
SENTINEL_ID = 93                               # '~' : present in train.bin, absent from all v1 prompt/target ids
SEP_ID = 198                                   # '\n'
SPAN_MIN, SPAN_MAX = 1, 3
EPISODE_MIN_POS = 8
INC_COPY_FRAC = 0.5
CTX_PASSAGE = 64
EPISODE_MARGIN = 1024
EPISODE_TRIES = 24
OCC_SAMPLE_N = 4_000_000

GUARD_TOL = 0.02
VAL_CTX = 256
VAL_EVAL_BATCHES = 30
VAL_BATCH = 192
VAL_EVAL_CHUNK = 48
TOKEN_FREQ_N = 12_000_000

RETRO_CHUNK = 48
RETRO_NB = 2
RETRO_DIM = 128
RETRO_HEADS = 4
RETRO_LAYERS = (1, 4)                          # cross-attn inserted after blocks 1 and 4 (0-based)
STORE_STRIDE = 384                             # ~119k chunks over 45.72M train tokens
HASH_DIM = 1024
HASH_BIGRAM_W = 0.7
RETRIEVE_EXCLUDE = 2048
WRONGBOOK_FRAC = 0.25

COPY_RANK = 64
COPY_GATE_INIT_BIAS = -4.0                     # g0 = sigmoid(-4) ~ 0.018: starts inside the retention tolerance
COPY_GATE_CLAMP = 1e-6

V1_BOOK_IDS = (24, 82, 121, 144, 62, 165)
V2_BOOK_IDS = (77, 222, 269, 166, 95, 326, 130, 168, 365, 1122, 383, 790)
SUITE_SHA_EXPECTED = "d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c"
V2_SHA_EXPECTED = "f90ccbeafe84a0bcf84dfb39ed7e2c2cf07adb7ff9491d4ba080e187fa1c9e25"
CKPT_SHA_EXPECTED = "9ccb5a81e314582152def9ac11abdd6d3d719d9ac2f2a2698d720cd0d9b578c8"

# published frozen-v1 base rows (merged base must reproduce these with the same scorer)
BASE_REFERENCE = {
    "cloze_open": {"n": 144, "correct": 4, "mean_nll_per_token": 6.4178},
    "cloze_mc": {"n": 144, "correct": 104},
    "paraphrase": {"n": 144, "correct": 0, "mean_nll_per_token": 11.5577},
    "lm_block": {"n_blocks": 12, "bpb": 1.3507, "top1": 0.3295},
}

FAMILIES = ("cloze_open", "cloze_mc", "paraphrase", "lm_block")

CONDITION_SPECS = {
    "c0_ntp":          {"kind": "plain", "objective": "ntp",   "targets": "true",   "retrieve": "none"},
    "c1_objective":    {"kind": "plain", "objective": "mixed", "targets": "true",   "retrieve": "none"},
    "c1_randomspan":   {"kind": "plain", "objective": "mixed", "targets": "random", "retrieve": "none"},
    "c2_copy":         {"kind": "copy",  "objective": "mixed", "targets": "true",   "retrieve": "none"},
    "c2_shuffled":     {"kind": "copy",  "objective": "mixed", "targets": "random", "retrieve": "none"},
    "c3_retro":        {"kind": "retro", "objective": "ntp",   "targets": "true",   "retrieve": "true"},
    "c3_random":       {"kind": "retro", "objective": "ntp",   "targets": "true",   "retrieve": "random"},
    "c3_wrongbook":    {"kind": "retro", "objective": "ntp",   "targets": "true",   "retrieve": "wrongbook"},
    "c3_noretrieval":  {"kind": "retro", "objective": "ntp",   "targets": "true",   "retrieve": "none"},
}
CONDITIONS = tuple(CONDITION_SPECS)
PRIMARY_CONDITIONS = ("c0_ntp", "c1_objective", "c2_copy", "c3_retro")
RUN_ORDER = ("c0_ntp", "c1_objective", "c1_randomspan", "c2_copy", "c2_shuffled",
             "c3_retro", "c3_random", "c3_wrongbook", "c3_noretrieval")
ARMS = ("c1_objective", "c2_copy", "c3_retro")
ARM_CONTROLS = {
    "c1_objective": ("c1_randomspan",),
    "c2_copy": ("c2_shuffled",),
    "c3_retro": ("c3_random", "c3_wrongbook", "c3_noretrieval"),
}
ARM_PRIMARY_CONTROL = {"c1_objective": "c1_randomspan", "c2_copy": "c2_shuffled", "c3_retro": "c3_random"}
EVAL_PLUGS = {"c2_copy": ("gateoff", "gate1"), "c3_retro": ("random", "wrongbook", "none")}

TINY_CFG = {"arch": "v2", "vocab_size": VOCAB, "d_model": 64, "n_layers": 2, "n_heads": 2,
            "n_kv_heads": 2, "d_ff": 128, "ctx": 64, "dropout": 0.0, "theta": 10000.0,
            "mlp": "gelu", "norm": "rmsnorm", "pos_emb": "rope", "name": "pathways_tiny"}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha_or_none(path):
    p = Path(path)
    return gs.sha256_file(p) if p.exists() else None


def seed_all(seed: int = SEED):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def device_of(args_device=None):
    return torch.device(args_device or ("cuda" if torch.cuda.is_available() else "cpu"))


# --------------------------------------------------------------- frozen suite
def load_v1_tasks():
    meta = json.loads(TASKS_META_PATH.read_text(encoding="utf-8"))
    sha = gs.sha256_file(TASKS_PATH)
    if sha != meta.get("tasks_sha256") or sha != SUITE_SHA_EXPECTED:
        raise RuntimeError(f"frozen v1 tasks sha mismatch: {sha}")
    tasks = [json.loads(l) for l in TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    return tasks, meta, sha


def verify_frozen():
    sha = gs.sha256_file(TASKS_PATH)
    if sha != SUITE_SHA_EXPECTED:
        raise RuntimeError(f"frozen v1 tasks sha verification failed: {sha}")
    return sha


# ----------------------------------------------------------- train boundaries
def load_boundaries():
    data = json.loads(BOUNDARIES.read_text(encoding="utf-8"))
    return data, data["boundaries"]


def book_ranges_for_windows(boundaries, ctx: int = CTX):
    out = []
    for b in boundaries:
        s = int(b["tok_start"])
        e = int(b["tok_end"]) - ctx + 1
        if e > s:
            out.append((int(b["book_id"]), s, e))
    return out


def chunk_book_ids(boundaries, starts):
    """Book id of each absolute token start offset (boundaries sorted by tok_start)."""
    ts = np.asarray([int(b["tok_start"]) for b in boundaries], dtype=np.int64)
    bids = np.asarray([int(b["book_id"]) for b in boundaries], dtype=np.int64)
    idx = np.searchsorted(ts, np.asarray(starts, dtype=np.int64), side="right") - 1
    idx = np.clip(idx, 0, len(ts) - 1)
    return bids[idx]


# --------------------------------------------------------------- windows/leak
def window_hashes(arr, k: int = 16) -> np.ndarray:
    a = np.asarray(arr, dtype=np.uint64)
    if len(a) < k:
        return np.zeros(0, dtype=np.uint64)
    nwin = len(a) - k + 1
    h = np.zeros(nwin, dtype=np.uint64)
    mult = np.uint64(0x100000001B3)
    for j in range(k):
        h = h * mult + (a[j:j + nwin] + np.uint64(1))
    return h


def collect_frozen_shingles(k: int = 16):
    shingles, missing = [], []
    for bid in V1_BOOK_IDS:
        p = ROOT / "data" / "general_semantics_books" / f"pg{bid}.ids.npy"
        if not p.exists():
            missing.append(str(p)); continue
        shingles.append(window_hashes(np.load(p), k))
    for bid in V2_BOOK_IDS:
        p = ROOT / "data" / "general_semantics_books_v2" / f"pg{bid}.ids.npy"
        if not p.exists():
            missing.append(str(p)); continue
        shingles.append(window_hashes(np.load(p), k))
    if not shingles:
        return np.zeros(0, dtype=np.uint64), missing
    arr = np.unique(np.concatenate(shingles))
    return arr, missing


def sample_windows(ranges, steps, batch, seed, accept_fn=None, max_tries=2000):
    """Deterministic window offsets inside single train books (same seed -> same stream)."""
    lens = np.asarray([max(0, e - s) for _, s, e in ranges], dtype=np.float64)
    probs = lens / lens.sum()
    rng = np.random.default_rng(int(seed))
    out, rejected = [], 0
    for _ in range(int(steps)):
        rows = []
        bis = rng.choice(len(ranges), size=int(batch), p=probs)
        for bi in bis:
            bid, s, e = ranges[int(bi)]
            for _try in range(max_tries):
                off = int(rng.integers(int(s), int(e)))
                if accept_fn is None or accept_fn(off):
                    rows.append([off, int(bid)])
                    break
                rejected += 1
            else:
                raise RuntimeError("could not sample a clean window")
        out.append(rows)
    return out, rejected


def windows_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    bdata, boundaries = load_boundaries()
    ranges = book_ranges_for_windows(boundaries, CTX)
    shingle_arr, missing = collect_frozen_shingles(16)
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")

    def window_clean(off):
        arr = np.asarray(mm[int(off):int(off) + CTX], dtype=np.uint64)
        ws = window_hashes(arr, 16)
        if len(ws) == 0 or len(shingle_arr) == 0:
            return True
        pos = np.searchsorted(shingle_arr, ws)
        pos = np.clip(pos, 0, len(shingle_arr) - 1)
        return not bool((shingle_arr[pos] == ws).any())

    n_steps = int(args.steps or STEPS)
    steps, n_rejected = sample_windows(ranges, n_steps, BATCH, DATA_SEED, accept_fn=window_clean)
    cmeta = json.loads(CORPUS_META.read_text(encoding="utf-8"))
    used = set(int(x) for x in cmeta["train_ids"]) | set(int(x) for x in cmeta["val_ids"]) | \
        set(int(x) for x in cmeta["stream_ids"])
    forbidden = set(V1_BOOK_IDS) | set(V2_BOOK_IDS)
    overlap = sorted(used & forbidden)
    used_books = sorted({int(b) for step in steps for _, b in step})
    payload = {
        "schema": "pathways_16k_windows_v1",
        "created_utc": now_utc(),
        "seed": DATA_SEED,
        "batch": BATCH,
        "ctx": CTX,
        "steps": n_steps,
        "n_windows": n_steps * BATCH,
        "n_token_positions": n_steps * BATCH * CTX,
        "n_books_used": len(used_books),
        "n_rejected_frozen_shingle_windows": int(n_rejected),
        "shingle_k_rejection": 16,
        "frozen_shingles_missing": missing,
        "book_id_overlap_corpus_vs_v1_v2": overlap,
        "train_bin_sha256": sha_or_none(TRAIN_BIN),
        "boundaries_sha256": gs.sha256_file(BOUNDARIES),
        "steps_data": steps,
    }
    WINDOWS_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[pw-win] wrote {WINDOWS_PATH} windows={n_steps * BATCH} books={len(used_books)} "
          f"rejected_shingle_windows={n_rejected} overlap={overlap}", flush=True)
    if overlap:
        raise RuntimeError(f"forbidden book ids present in corpus_v2: {overlap}")
    return payload


def load_windows():
    if not WINDOWS_PATH.exists():
        raise FileNotFoundError(f"missing {WINDOWS_PATH}; run `windows` first")
    return json.loads(WINDOWS_PATH.read_text(encoding="utf-8"))


def leakage_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    win = load_windows()
    shingle_arr, missing = collect_frozen_shingles(16)
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    n_win = 0
    hit_windows = 0
    for step in win["steps_data"]:
        for off, _bid in step:
            n_win += 1
            arr = np.asarray(mm[int(off):int(off) + CTX], dtype=np.uint64)
            ws = window_hashes(arr, 16)
            if len(ws) == 0 or len(shingle_arr) == 0:
                continue
            pos = np.clip(np.searchsorted(shingle_arr, ws), 0, len(shingle_arr) - 1)
            if bool((shingle_arr[pos] == ws).any()):
                hit_windows += 1
    rep = {
        "schema": "pathways_16k_leakage_v1",
        "created_utc": now_utc(),
        "n_windows_checked": n_win,
        "n_windows_with_frozen_16tok_shingle": int(hit_windows),
        "window_match_rate": round(hit_windows / max(n_win, 1), 8),
        "shingle_k": 16,
        "frozen_books": {"v1": list(V1_BOOK_IDS), "v2": list(V2_BOOK_IDS)},
        "frozen_shingles_missing": missing,
        "windows_sha256": sha_or_none(WINDOWS_PATH),
        "train_bin_sha256": sha_or_none(TRAIN_BIN),
        "note": "window stream is train-only (corpus_v2/v2_16k/train.bin); frozen suite books are disjoint from corpus_v2",
    }
    LEAKAGE_PATH.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"[pw-leak] windows={n_win} hits={hit_windows} rate={rep['window_match_rate']}", flush=True)
    return rep


# ------------------------------------------------------------------ episodes
_P64 = np.uint64(0x100000001B3)
_SEED64 = np.uint64(0x9E3779B97F4A7C15)


def span_hash64(cols):
    """Deterministic 64-bit hash of an L-token span (cols: list of 1-D int arrays)."""
    L = len(cols)
    h = np.full(len(cols[0]), _SEED64 ^ np.uint64(L), dtype=np.uint64)
    for a in cols:
        h = h * _P64 + (np.asarray(a, dtype=np.uint64) + np.uint64(1))
    # keep 63 bits so the hash fits in int64 (fast native searchsorted)
    return (h & np.uint64(0x7FFFFFFFFFFFFFFF)).astype(np.int64)


def build_occurrence_table(mm, n_sample=OCC_SAMPLE_N, seed=DATA_SEED, max_len=SPAN_MAX):
    """Sorted (hash, pos) tables for 1..max_len token spans over sampled train positions."""
    n = len(mm)
    rng = np.random.default_rng(int(seed))
    pos = rng.integers(0, n - max_len - 70, size=int(n_sample), dtype=np.int64)
    toks = [np.asarray(mm[pos + j], dtype=np.int64) for j in range(max_len)]
    tables = {}
    for L in range(1, max_len + 1):
        h = span_hash64(toks[:L])
        order = np.lexsort((pos, h))
        tables[L] = (h[order], pos[order])
    return tables


def find_other_occurrence(tables, gold, base_pos, margin=EPISODE_MARGIN, n_train=None):
    L = len(gold)
    if L not in tables:
        return -1
    h = int(span_hash64([np.asarray(gold, dtype=np.int64)])[0])
    hs, ps = tables[L]
    lo = int(np.searchsorted(hs, h, side="left"))
    hi = int(np.searchsorted(hs, h, side="right"))
    if hi <= lo:
        return -1
    pgroup = ps[lo:hi]                       # sorted by position inside an equal-hash group
    hi_valid = (int(n_train) - CTX_PASSAGE - 1) if n_train is not None else int(pgroup[-1])
    # first candidate at/after base_pos + margin
    k = int(np.searchsorted(pgroup, int(base_pos) + int(margin), side="left"))
    if k < len(pgroup) and int(pgroup[k]) <= hi_valid:
        return int(pgroup[k])
    # else the last candidate at/before base_pos - margin
    k2 = int(np.searchsorted(pgroup, int(base_pos) - int(margin), side="right")) - 1
    if k2 >= 0 and int(pgroup[k2]) >= 40:
        return int(pgroup[k2])
    return -1


def episodes_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    win = load_windows()
    n_steps = int(win["steps"])
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    n_train = len(mm)
    t0 = time.time()
    tables = build_occurrence_table(mm, seed=DATA_SEED)
    print(f"[pw-ep] occurrence table built in {time.time() - t0:.1f}s (sample {OCC_SAMPLE_N})", flush=True)
    n_ep = n_steps * EPISODE_SLOTS
    kind = np.zeros(n_ep, dtype=np.int8)          # 0 = masked-span, 1 = in-context copy
    p_arr = np.zeros(n_ep, dtype=np.int16)        # body offset of the gold span
    l_arr = np.zeros(n_ep, dtype=np.int8)
    gold = np.zeros((n_ep, SPAN_MAX), dtype=np.int16)
    ctx_pos = np.full(n_ep, -1, dtype=np.int32)   # absolute train.bin position of context passage start
    fallback = np.zeros(n_ep, dtype=bool)
    t1 = time.time()
    for s in range(n_steps):
        for j in range(EPISODE_SLOTS):
            idx = s * EPISODE_SLOTS + j
            off, _bid = win["steps_data"][s][BATCH - EPISODE_SLOTS + j]
            off = int(off)
            rng = np.random.default_rng(np.random.SeedSequence([DATA_SEED, s, j, 20261223]))
            want_incopy = bool(rng.random() < INC_COPY_FRAC)
            got = False
            last = None
            for _try in range(EPISODE_TRIES):
                L = int(rng.integers(SPAN_MIN, SPAN_MAX + 1))
                body_len = (CTX - CTX_PASSAGE - 1) if want_incopy else CTX
                p = int(rng.integers(EPISODE_MIN_POS, body_len - L))
                g = [int(x) for x in np.asarray(mm[off + p:off + p + L])]
                if SENTINEL_ID in g:
                    continue
                last = (L, p, g)
                if want_incopy:
                    q = find_other_occurrence(tables, g, off + p, n_train=n_train)
                    if q < 0:
                        continue
                    kind[idx] = 1
                    ctx_pos[idx] = int(q - 40)
                    p_arr[idx], l_arr[idx] = p, L
                    gold[idx, :L] = g
                    got = True
                    break
                else:
                    kind[idx] = 0
                    p_arr[idx], l_arr[idx] = p, L
                    gold[idx, :L] = g
                    got = True
                    break
            if not got:
                # deterministic fallback: masked-span episode with the last candidate drawn
                L, p, g = last if last is not None else (1, EPISODE_MIN_POS, [int(mm[off + EPISODE_MIN_POS])])
                kind[idx] = 0
                p_arr[idx], l_arr[idx] = p, L
                gold[idx, :L] = g
                fallback[idx] = True
    el = time.time() - t1
    np.savez(
        EPISODES_PATH,
        kind=kind, p=p_arr, L=l_arr, gold=gold, ctx_pos=ctx_pos, fallback=fallback,
        meta=json.dumps({
            "schema": "pathways_16k_episodes_v1",
            "created_utc": now_utc(),
            "seed": DATA_SEED,
            "steps": n_steps,
            "episode_slots": EPISODE_SLOTS,
            "n_episodes": int(n_ep),
            "n_incopy": int((kind == 1).sum()),
            "n_masked": int((kind == 0).sum()),
            "n_fallback": int(fallback.sum()),
            "sentinel_id": SENTINEL_ID, "sep_id": SEP_ID,
            "ctx_passage": CTX_PASSAGE, "span_min": SPAN_MIN, "span_max": SPAN_MAX,
            "episode_min_pos": EPISODE_MIN_POS, "incopy_frac": INC_COPY_FRAC,
            "episode_margin": EPISODE_MARGIN, "occ_sample_n": OCC_SAMPLE_N,
            "windows_sha256": sha_or_none(WINDOWS_PATH),
            "train_bin_sha256": sha_or_none(TRAIN_BIN),
        }),
    )
    summ = {"n_episodes": int(n_ep), "n_incopy": int((kind == 1).sum()),
            "n_masked": int((kind == 0).sum()), "n_fallback": int(fallback.sum()),
            "elapsed_s": round(el, 1)}
    print(f"[pw-ep] wrote {EPISODES_PATH} {summ}", flush=True)
    return summ


def load_episodes():
    if not EPISODES_PATH.exists():
        raise FileNotFoundError(f"missing {EPISODES_PATH}; run `episodes` first")
    d = np.load(EPISODES_PATH, allow_pickle=False)
    return {k: d[k] for k in d.files}


def make_episode(mm, ep, random_gold=None):
    """Materialize one episode -> (x[256] int64, loss_positions list[int], target_ids list[int]).

    loss_positions are input positions t whose logits predict the next token (target), i.e. the
    gold span token at position q is scored from input position q-1.
    """
    kind = int(ep["kind"]); p = int(ep["p"]); L = int(ep["L"]); off = int(ep["off"])
    gold = [int(x) for x in ep["gold"][:L]]
    if random_gold is not None:
        gold = [int(x) for x in random_gold[:L]]
    if kind == 0:
        body = np.asarray(mm[off:off + CTX], dtype=np.int64).copy()
        x = body
        base = 0
    else:
        body_len = CTX - CTX_PASSAGE - 1
        body = np.asarray(mm[off:off + body_len], dtype=np.int64).copy()
        cp = int(ep["ctx_pos"])
        ctx = np.asarray(mm[cp:cp + CTX_PASSAGE], dtype=np.int64)
        x = np.concatenate([ctx, np.asarray([SEP_ID], dtype=np.int64), body])
        base = CTX_PASSAGE + 1
    x[p + base:p + base + L] = SENTINEL_ID
    loss_pos = [base + p + i - 1 for i in range(L)]
    return x, loss_pos, gold


# --------------------------------------------------------- RETRO chunk store
def hash_keys(chunks, idf, dim=HASH_DIM, bigram_w=HASH_BIGRAM_W, block=8192):
    """Hashed TF-IDF unigram+bigram keys for token chunks (chunks: (n, C) int with -1 padding)."""
    chunks = np.asarray(chunks, dtype=np.int64)
    nq, C = chunks.shape
    valid = chunks >= 0
    u = np.where(valid, chunks, 0)
    out = np.zeros((nq, dim), dtype=np.float32)
    for b0 in range(0, nq, int(block)):
        b1 = min(nq, b0 + int(block))
        nb = b1 - b0
        ub = u[b0:b1]; vb = valid[b0:b1]
        rows = np.arange(nb, dtype=np.int64)[:, None]
        hu = (ub.astype(np.uint64) * np.uint64(2654435761) + np.uint64(1013904223)) & np.uint64(0xFFFFFFFF)
        bu = ((hu >> np.uint64(9)) % np.uint64(dim)).astype(np.int64)
        su = np.where((hu & np.uint64(1)) == 0, 1.0, -1.0) * idf[ub]
        su = np.where(vb, su, 0.0)
        keys = np.bincount((rows * dim + bu).ravel(), weights=su.ravel(),
                           minlength=nb * dim).reshape(nb, dim).astype(np.float32)
        if C >= 2:
            a = ub[:, :-1]; b = ub[:, 1:]
            v2 = vb[:, :-1] & vb[:, 1:]
            pair = a.astype(np.uint64) * np.uint64(VOCAB) + b.astype(np.uint64)
            hb = pair * np.uint64(0x9E3779B97F4A7C15) + np.uint64(0xBF58476D1CE4E5B9)
            hb = hb ^ (hb >> np.uint64(29))
            bb = ((hb >> np.uint64(7)) % np.uint64(dim)).astype(np.int64)
            sb = np.where((hb & np.uint64(1)) == 0, 1.0, -1.0) * float(bigram_w)
            sb = np.where(v2, sb, 0.0)
            rows2 = np.arange(nb, dtype=np.int64)[:, None]
            keys += np.bincount((rows2 * dim + bb).ravel(), weights=sb.ravel(),
                                minlength=nb * dim).reshape(nb, dim).astype(np.float32)
        nrm = np.linalg.norm(keys, axis=1, keepdims=True)
        out[b0:b1] = keys / np.maximum(nrm, 1e-6)
    return out


def build_store_arrays(train_arr, boundaries, chunk=RETRO_CHUNK, stride=STORE_STRIDE, dim=HASH_DIM):
    """Deterministic train-only chunk store: tokens, hashed keys, book ids, starts, idf."""
    n = len(train_arr)
    starts = np.arange(0, n - chunk + 1, stride, dtype=np.int64)
    arr = np.asarray(train_arr[:int(starts[-1]) + chunk])
    view = np.lib.stride_tricks.as_strided(
        arr, shape=(len(starts), chunk), strides=(stride * arr.itemsize, arr.itemsize), writeable=False)
    tokens = np.array(view, dtype=np.int64)
    # document frequency of unigrams over the store (for idf)
    s = np.sort(tokens, axis=1)
    first = np.ones_like(s, dtype=bool)
    first[:, 1:] = s[:, 1:] != s[:, :-1]
    df = np.bincount(s[first].ravel(), minlength=VOCAB).astype(np.float64)
    idf = np.log((len(starts) + 1.0) / (df + 1.0))
    idf[df == 0] = 0.0
    keys = hash_keys(tokens, idf.astype(np.float32), dim)
    book_id = chunk_book_ids(boundaries, starts)
    return {"tokens": tokens.astype(np.int64), "keys": keys, "start": starts,
            "book_id": book_id.astype(np.int64), "idf": idf.astype(np.float32)}


def store_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    _bdata, boundaries = load_boundaries()
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    t0 = time.time()
    s = build_store_arrays(mm, boundaries)
    np.savez(STORE_PATH, tokens=s["tokens"].astype(np.uint16), keys=s["keys"].astype(np.float16),
             start=s["start"], book_id=s["book_id"].astype(np.int32), idf=s["idf"])
    meta = {
        "schema": "pathways_16k_store_v1", "created_utc": now_utc(),
        "n_chunks": int(len(s["start"])), "chunk": RETRO_CHUNK, "stride": STORE_STRIDE,
        "hash_dim": HASH_DIM, "bigram_w": HASH_BIGRAM_W,
        "n_books": int(len(np.unique(s["book_id"]))),
        "first_start": int(s["start"][0]), "last_start": int(s["start"][-1]),
        "train_bin_sha256": sha_or_none(TRAIN_BIN), "store_sha256": sha_or_none(STORE_PATH),
        "elapsed_s": round(time.time() - t0, 1),
        "note": "train-only store built from corpus_v2/v2_16k/train.bin; key = hashed TF-IDF unigram+bigram index",
    }
    (ART / "store_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[pw-store] wrote {STORE_PATH} chunks={meta['n_chunks']} books={meta['n_books']} "
          f"({meta['elapsed_s']}s)", flush=True)
    return meta


class Retriever:
    """Chunk-level retriever over a train-only store (true / random / wrongbook / none)."""

    def __init__(self, store, device, chunk=RETRO_CHUNK, n_neighbors=RETRO_NB,
                 exclude=RETRIEVE_EXCLUDE, wrongbook_frac=WRONGBOOK_FRAC):
        self.tokens = np.asarray(store["tokens"], dtype=np.int64)          # (N, C)
        self.start = np.asarray(store["start"], dtype=np.int64)            # (N,)
        self.book = np.asarray(store["book_id"], dtype=np.int64)           # (N,)
        self.idf = np.asarray(store["idf"], dtype=np.float32)
        self.chunk = int(chunk)
        self.nb = int(n_neighbors)
        self.exclude = int(exclude)
        self.wrongbook_frac = float(wrongbook_frac)
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        self.n, self.c = self.tokens.shape
        self.dim = int(store["keys"].shape[1])
        self.keys = torch.from_numpy(np.asarray(store["keys"], dtype=np.float32)).to(device)
        self.tokens_t = torch.from_numpy(self.tokens.astype(np.int64)).to(device)
        # book index (compact) and per-book store index ranges
        ub, inv = np.unique(self.book, return_inverse=True)
        self.books = ub
        self.book_idx = inv.astype(np.int64)
        self.book_ranges = {}
        for bi in range(len(ub)):
            idxs = np.flatnonzero(inv == bi)
            self.book_ranges[int(ub[bi])] = (int(idxs[0]), int(idxs[-1]) + 1)
        self.book_idx_t = torch.from_numpy(self.book_idx).to(device)
        self.n_books = len(ub)

    @classmethod
    def from_file(cls, store_path=STORE_PATH, device="cpu", **kw):
        d = np.load(store_path, allow_pickle=False)
        store = {k: d[k] for k in d.files}
        return cls(store, device, **kw)

    @classmethod
    def from_train_array(cls, train_arr, boundaries, device="cpu", stride=4096, **kw):
        s = build_store_arrays(train_arr, boundaries, stride=stride)
        return cls(s, device, **kw)

    def _q_positions(self, q_pos, q_book, nq, nc, B):
        return q_pos, q_book

    def retrieve(self, x_ids, mode="true", q_pos=None, q_book=None, seed_key=0):
        """Retrieve nb chunks per input chunk.

        x_ids: (B, T) long tensor (input sequence, on device or CPU).
        q_pos / q_book: optional (B, nc) int arrays giving the train.bin source position and
        book id of each query chunk (training) -> used for the same-location exclusion and for
        the wrong-book control.  Eval queries (unseen v1 books) pass None.
        Returns (nh_ids (B, nc, nb*C) long on device, stats) or (None, stats) for mode == "none".
        """
        B, T = int(x_ids.shape[0]), int(x_ids.shape[1])
        nc = int(math.ceil(T / self.c))
        if mode == "none":
            return None, {"mode": "none", "n_queries": B * nc}
        x_np = x_ids.detach().to("cpu").numpy() if torch.is_tensor(x_ids) else np.asarray(x_ids)
        padded = np.full((B, nc * self.c), -1, dtype=np.int64)
        padded[:, :T] = x_np
        chunks = padded.reshape(B * nc, self.c)
        qv = hash_keys(chunks, self.idf, self.dim)
        q = torch.from_numpy(qv).to(self.device)
        with torch.autocast(device_type=self.device.type, enabled=False):
            sims = (q.float() @ self.keys.float().t())                   # (nq, N) float32
        nq = B * nc
        if mode == "random":
            rng = np.random.default_rng(int(seed_key))
            idx = rng.integers(0, self.n, size=(nq, self.nb))
            idx_t = torch.from_numpy(idx.astype(np.int64)).to(self.device)
        elif mode in ("true", "wrongbook"):
            neg = float("-inf")
            if q_book is not None and q_pos is not None:
                qb = np.asarray(q_book).reshape(nq)
                qp = np.asarray(q_pos).reshape(nq)
                for i in range(nq):
                    b = int(qb[i])
                    if b < 0 or b not in self.book_ranges:
                        continue
                    lo_b, hi_b = self.book_ranges[b]
                    if mode == "wrongbook":
                        sims[i, lo_b:hi_b] = neg
                        continue
                    lo = int(np.searchsorted(self.start[lo_b:hi_b], qp[i] - self.exclude)) + lo_b
                    hi = int(np.searchsorted(self.start[lo_b:hi_b], qp[i] + self.exclude)) + lo_b
                    if hi > lo:
                        sims[i, lo:hi] = neg
            if mode == "wrongbook":
                bm = torch.full((nq, self.n_books), float("-inf"), device=self.device, dtype=sims.dtype)
                bm.scatter_reduce_(1, self.book_idx_t[None, :].expand(nq, -1), sims, reduce="amax",
                                   include_self=True)
                bm_fin = torch.where(torch.isfinite(bm), bm, torch.full_like(bm, float("inf")))
                bm_sorted = torch.sort(bm_fin, dim=1).values
                k_thr = min(self.n_books, max(1, int(self.wrongbook_frac * self.n_books)))
                thr = bm_sorted[:, k_thr - 1:k_thr]                      # 25th pct of book max-sim
                allowed_books = (bm <= thr) & torch.isfinite(bm)         # (nq, n_books)
                allowed = allowed_books[:, self.book_idx_t]              # (nq, N)
                sims = sims.masked_fill(~allowed, neg)
            top = torch.topk(sims, k=self.nb, dim=1).indices              # (nq, nb)
            idx_t = top
        else:
            raise ValueError(f"unknown retrieve mode {mode}")
        nh = self.tokens_t[idx_t].reshape(B, nc, self.nb * self.c)       # (B, nc, nb*C)
        with torch.no_grad():
            top_sim = torch.gather(sims, 1, idx_t[:, :1]).mean().item() if mode != "random" else None
        return nh, {"mode": mode, "n_queries": int(nq), "top1_sim_mean": top_sim}

    def top_indices(self, x_ids, mode="true", q_pos=None, q_book=None, seed_key=0):
        """Same as retrieve but returns just the (B, nc, nb) store indices (diagnostics)."""
        B, T = int(x_ids.shape[0]), int(x_ids.shape[1])
        nc = int(math.ceil(T / self.c))
        x_np = x_ids.detach().to("cpu").numpy() if torch.is_tensor(x_ids) else np.asarray(x_ids)
        padded = np.full((B, nc * self.c), -1, dtype=np.int64)
        padded[:, :T] = x_np
        chunks = padded.reshape(B * nc, self.c)
        qv = hash_keys(chunks, self.idf, self.dim)
        q = torch.from_numpy(qv).to(self.device)
        with torch.autocast(device_type=self.device.type, enabled=False):
            sims = (q.float() @ self.keys.float().t())
        nq = B * nc
        if mode == "random":
            rng = np.random.default_rng(int(seed_key))
            idx = rng.integers(0, self.n, size=(nq, self.nb))
            return idx.reshape(B, nc, self.nb)
        neg = float("-inf")
        if q_book is not None and q_pos is not None:
            qb = np.asarray(q_book).reshape(nq); qp = np.asarray(q_pos).reshape(nq)
            for i in range(nq):
                b = int(qb[i])
                if b < 0 or b not in self.book_ranges:
                    continue
                lo_b, hi_b = self.book_ranges[b]
                if mode == "wrongbook":
                    sims[i, lo_b:hi_b] = neg; continue
                lo = int(np.searchsorted(self.start[lo_b:hi_b], qp[i] - self.exclude)) + lo_b
                hi = int(np.searchsorted(self.start[lo_b:hi_b], qp[i] + self.exclude)) + lo_b
                if hi > lo:
                    sims[i, lo:hi] = neg
        if mode == "wrongbook":
            bm = torch.full((nq, self.n_books), neg, device=self.device, dtype=sims.dtype)
            bm.scatter_reduce_(1, self.book_idx_t[None, :].expand(nq, -1), sims, reduce="amax",
                               include_self=True)
            bm_fin = torch.where(torch.isfinite(bm), bm, torch.full_like(bm, float("inf")))
            bm_sorted = torch.sort(bm_fin, dim=1).values
            k_thr = min(self.n_books, max(1, int(self.wrongbook_frac * self.n_books)))
            thr = bm_sorted[:, k_thr - 1:k_thr]
            allowed = (bm <= thr) & torch.isfinite(bm)
            allowed = allowed[:, self.book_idx_t]
            sims = sims.masked_fill(~allowed, neg)
        return torch.topk(sims, k=self.nb, dim=1).indices.reshape(B, nc, self.nb).cpu().numpy()


# --------------------------------------------------------------- model parts
import hashlib  # noqa: E402


def lora_delta_weight(A: torch.Tensor, B: torch.Tensor, scale: float) -> torch.Tensor:
    """Delta weight [out, in] for LoRALinear y = base(x) + scale * (x A) B."""
    return ((A.float() @ B.float()) * float(scale)).t()


def merge_lora_into(model, lora_path):
    """Merge an own-cortex sleep LoRA exactly into the base weights (in place)."""
    from sleep_cortex import load_lora_own, lora_modules
    meta = load_lora_own(model, str(lora_path))
    mods = lora_modules(model)
    with torch.no_grad():
        for i, name, mod in mods:
            w = mod.base.weight
            w.data.add_(lora_delta_weight(mod.A, mod.B, mod.scale).to(w.dtype))
            parent = model.blocks[i]
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], mod.base)
    return {"lora_meta": dict(meta or {}), "n_modules": len(mods)}


def compute_merged_base(device="cpu"):
    """Load best.pt, merge sibling sleep_lora.pt exactly, return (config, state_dict, info)."""
    from train_cortex import load_checkpoint
    if sha_or_none(CKPT) != CKPT_SHA_EXPECTED:
        raise RuntimeError(f"base checkpoint sha mismatch: {sha_or_none(CKPT)}")
    model, ck = load_checkpoint(CKPT, device=device)
    info = merge_lora_into(model, LORA)
    sd = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
    info = dict(info)
    info.update({"checkpoint_sha256": sha_or_none(CKPT), "sleep_lora_sha256": sha_or_none(LORA)})
    return dict(ck["config"]), sd, info


def state_sha256(sd) -> str:
    h = hashlib.sha256()
    for k in sorted(sd):
        t = sd[k].detach().to("cpu").contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(str(t.shape).encode("utf-8"))
        h.update(t.tobytes())
    return h.hexdigest()


_MERGED_CACHE = {}


def get_merged_state():
    """(config, state_dict, merge_info): from MERGED_BASE if present else computed from base+lora."""
    if "v" in _MERGED_CACHE:
        return _MERGED_CACHE["v"]
    if MERGED_BASE.exists():
        ck = torch.load(MERGED_BASE, map_location="cpu", weights_only=False)
        sd = ck["model"]
        rec = (ck.get("merge_info") or {}).get("state_sha256")
        if rec and state_sha256(sd) != rec:
            raise RuntimeError(f"merged_base.pt state sha mismatch: {state_sha256(sd)[:12]} != {rec[:12]}")
        out = (dict(ck["config"]), sd, ck.get("merge_info", {}))
    else:
        out = compute_merged_base("cpu")
    _MERGED_CACHE["v"] = out
    return out


class PointerCopyHead(nn.Module):
    """Pointer-copy distribution over input tokens + learned gate mixed with the vocab softmax.

    p = (1-g) * p_vocab + g * p_copy, p_copy(v) = sum_{j<=t, x_j = v} softmax_j(h_t^T W_q W_k^T E_{x_j}).
    Copy attention is causal-inclusive (source positions j <= t of the input sequence).
    """

    def __init__(self, d: int = D_MODEL, rank: int = COPY_RANK, gate_bias: float = COPY_GATE_INIT_BIAS):
        super().__init__()
        self.d = int(d)
        self.rank = int(rank)
        self.W_q = nn.Linear(d, rank, bias=False)
        self.W_k = nn.Linear(d, rank, bias=False)
        self.gate = nn.Linear(2 * d, 1)
        for m in (self.W_q, self.W_k, self.gate):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.gate.bias)
        with torch.no_grad():
            self.gate.bias.fill_(float(gate_bias))
        self.gate_bias_init = float(gate_bias)

    @staticmethod
    def n_params_static(d: int = D_MODEL, rank: int = COPY_RANK) -> int:
        return int(2 * d * rank + (2 * d + 1))

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def log_mix_full(self, h, x_ids, tok_emb, logits, gate_mode="learned"):
        """Mixture log-probabilities for all positions. h (B,T,d), x_ids (B,T), logits (B,T,V)."""
        B, T, _ = h.shape
        E = tok_emb(x_ids)
        Hq = self.W_q(h)
        Kk = self.W_k(E)
        s = torch.matmul(Hq, Kk.transpose(1, 2)) / math.sqrt(self.rank)
        allow = torch.tril(torch.ones(T, T, dtype=torch.bool, device=h.device))
        s = s.masked_fill(~allow[None, :, :], float("-inf"))
        a = torch.softmax(s, dim=-1)
        p_copy = torch.zeros(B, T, logits.shape[-1], dtype=torch.float32, device=h.device)
        p_copy = p_copy.scatter_add_(2, x_ids[:, None, :].expand(B, T, T), a.float())
        c = torch.matmul(a, E)
        g = torch.sigmoid(self.gate(torch.cat([h, c], dim=-1))).squeeze(-1)
        return self._mix(logits.float(), p_copy, g, gate_mode), g

    def log_mix_at(self, h_sel, x_ids, pos_b, pos_t, tok_emb, logits_sel, gate_mode="learned"):
        """Mixture log-probabilities at M selected (batch, position) rows only."""
        M = h_sel.shape[0]
        T = x_ids.shape[1]
        E = tok_emb(x_ids)
        Eb = E[pos_b]                                   # (M, T, d)
        Hq = self.W_q(h_sel)                            # (M, r)
        Kk = self.W_k(Eb)                               # (M, T, r)
        s = torch.einsum("mr,mtr->mt", Hq, Kk) / math.sqrt(self.rank)
        j = torch.arange(T, device=x_ids.device)[None, :]
        allow = j <= pos_t[:, None]
        s = s.masked_fill(~allow, float("-inf"))
        a = torch.softmax(s, dim=-1)
        p_copy = torch.zeros(M, logits_sel.shape[-1], dtype=torch.float32, device=h_sel.device)
        p_copy = p_copy.scatter_add_(1, x_ids[pos_b], a.float())
        c = torch.einsum("mt,mtd->md", a, Eb)
        g = torch.sigmoid(self.gate(torch.cat([h_sel, c], dim=-1))).squeeze(-1)
        return self._mix(logits_sel.float(), p_copy, g, gate_mode), g

    def _mix(self, logits, p_copy, g, gate_mode="learned"):
        logpv = torch.log_softmax(logits, dim=-1)
        if gate_mode == "gateoff":
            return logpv
        logpc = torch.log(p_copy.clamp_min(1e-20))
        if gate_mode == "gate1":
            return logpc
        g = g.clamp(COPY_GATE_CLAMP, 1.0 - COPY_GATE_CLAMP)
        return torch.logaddexp(torch.log1p(-g).unsqueeze(-1) + logpv,
                               torch.log(g).unsqueeze(-1) + logpc)


class CrossBlock(nn.Module):
    """Small gated cross-attention over retrieved neighbour tokens for one decoder depth."""

    def __init__(self, d: int = D_MODEL, dim: int = RETRO_DIM, n_heads: int = RETRO_HEADS,
                 chunk: int = RETRO_CHUNK):
        super().__init__()
        dim = int(min(int(dim), int(d)))
        self.d = int(d)
        self.dim = dim
        self.n_heads = int(n_heads)
        assert dim % self.n_heads == 0
        self.hd = dim // self.n_heads
        self.chunk = int(chunk)
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d)
        self.q = nn.Linear(d, dim, bias=False)
        self.k = nn.Linear(d, dim, bias=False)
        self.v = nn.Linear(d, dim, bias=False)
        self.o = nn.Linear(dim, d, bias=False)
        for m in (self.q, self.k, self.v, self.o):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        self.gate = nn.Parameter(torch.zeros(1))

    @staticmethod
    def n_params_static(d: int = D_MODEL, dim: int = RETRO_DIM) -> int:
        dim = int(min(int(dim), int(d)))
        return int(4 * d * dim + 4 * d + 1)

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def forward(self, x, nh_emb, nh_mask=None):
        B, T, d = x.shape
        nc = nh_emb.shape[1]
        K = nh_emb.shape[2]
        C = self.chunk
        pad = nc * C - T
        xp = F.pad(x, (0, 0, 0, pad)) if pad > 0 else x
        xp = xp.reshape(B * nc, C, d)
        H = self.n_heads
        q = self.q(self.ln_q(xp)).view(B * nc, C, H, self.hd).transpose(1, 2)
        kv = self.ln_kv(nh_emb).reshape(B * nc, K, d)
        k = self.k(kv).view(B * nc, K, H, self.hd).transpose(1, 2)
        v = self.v(kv).view(B * nc, K, H, self.hd).transpose(1, 2)
        attn_mask = None
        if nh_mask is not None:
            attn_mask = (nh_mask.reshape(B * nc, K) > 0.5)[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        a = a.transpose(1, 2).contiguous().view(B * nc, C, self.dim)
        out = self.o(a).reshape(B, nc * C, d)[:, :T]
        return torch.tanh(self.gate) * out


class RetroStack(nn.Module):
    """Gated cross-attention stack + neighbour embeddings for RETRO-lite."""

    def __init__(self, d: int = D_MODEL, chunk: int = RETRO_CHUNK, nb: int = RETRO_NB,
                 dim: int = RETRO_DIM, n_heads: int = RETRO_HEADS, layers=RETRO_LAYERS):
        super().__init__()
        self.d = int(d)
        self.chunk = int(chunk)
        self.nb = int(nb)
        self.layers = tuple(int(i) for i in layers)
        self.nh_pos = nn.Embedding(self.nb * self.chunk, self.d)
        self.nh_slot = nn.Embedding(self.nb, self.d)
        nn.init.normal_(self.nh_pos.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.nh_slot.weight, mean=0.0, std=0.02)
        self.cross = nn.ModuleDict({str(i): CrossBlock(self.d, dim, n_heads, self.chunk)
                                    for i in self.layers})

    @staticmethod
    def n_params_static(d: int = D_MODEL, chunk: int = RETRO_CHUNK, nb: int = RETRO_NB,
                        dim: int = RETRO_DIM, n_layers_used: int = len(RETRO_LAYERS)) -> int:
        return int(nb * chunk * d + nb * d + n_layers_used * CrossBlock.n_params_static(d, dim))

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def prepare(self, backbone, nh_ids, nh_mask=None):
        """nh_ids (B, nc, nb*C) with -1 padding -> (nh_emb (B, nc, K, d), mask float or None)."""
        valid = (nh_ids >= 0)
        ids = nh_ids.clamp(min=0)
        E = backbone.tok_emb(ids)
        K = nh_ids.shape[-1]
        pos = torch.arange(K, device=nh_ids.device)
        slot = torch.arange(K, device=nh_ids.device) // self.chunk
        emb = E + self.nh_pos(pos)[None, None, :, :] + self.nh_slot(slot)[None, None, :, :]
        emb = emb * valid.unsqueeze(-1).to(emb.dtype)
        mask = None if nh_mask is None else nh_mask
        return emb, mask


class PathwaysModel(nn.Module):
    """Merged 16k CortexLMv2 backbone + optional copy decoder / RETRO-lite cross-attention."""

    def __init__(self, cfg, kind: str = "plain", seed: int = SEED, retro_chunk: int = RETRO_CHUNK,
                 retro_layers=RETRO_LAYERS, copy_rank: int = COPY_RANK):
        super().__init__()
        from arch_v2 import CortexLMv2
        self.cfg = dict(cfg)
        self.kind = str(kind)
        torch.manual_seed(int(seed))
        self.backbone = CortexLMv2(self.cfg)
        d = int(self.cfg["d_model"])
        self.copy = PointerCopyHead(d, rank=int(copy_rank)) if self.kind == "copy" else None
        self.retro = (RetroStack(d, chunk=int(retro_chunk), layers=retro_layers)
                      if self.kind == "retro" else None)

    def load_merged_state(self, state):
        self.backbone.load_state_dict(state, strict=True)
        if self.backbone.head.weight.data_ptr() != self.backbone.tok_emb.weight.data_ptr():
            raise RuntimeError("tied embedding/head weights broken after load_state_dict")

    def backbone_parameters(self):
        return list(self.backbone.parameters())

    def added_parameters(self):
        ps = []
        if self.copy is not None:
            ps += list(self.copy.parameters())
        if self.retro is not None:
            ps += list(self.retro.parameters())
        return ps

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def n_added_params(self) -> int:
        return int(sum(p.numel() for p in self.added_parameters()))

    def forward_hidden(self, ids, nh_ids=None, nh_mask=None):
        """ids (B,T) -> (h post-final-norm (B,T,d), logits (B,T,V)); cross-attn if retro+nbrs."""
        backbone = self.backbone
        x = backbone.tok_emb(ids)
        if backbone.use_rope:
            x = backbone.drop(x)
            cos, sin = backbone.rope_cos, backbone.rope_sin
        else:
            pos = torch.arange(ids.shape[1], device=ids.device)
            x = backbone.drop(x + backbone.pos_emb(pos)[None, :, :])
            cos = sin = None
        nh_emb = None
        if self.retro is not None and nh_ids is not None:
            nh_emb, nh_mask = self.retro.prepare(backbone, nh_ids, nh_mask)
        for bi, blk in enumerate(backbone.blocks):
            x = blk(x, cos, sin)
            if nh_emb is not None and str(bi) in self.retro.cross:
                x = x + self.retro.cross[str(bi)](x, nh_emb, nh_mask)
        h = backbone.ln_f(x)
        logits = backbone.head(h)
        return h, logits


def build_model(cond: str, device, train: bool = False, tiny_cfg=None, seed: int = SEED,
                merged_state=None, retro_chunk: int = RETRO_CHUNK):
    """Build a PathwaysModel for a condition; merged base init unless tiny_cfg given."""
    spec = CONDITION_SPECS[cond]
    if tiny_cfg is not None:
        cfg = dict(tiny_cfg)
        state = None
    else:
        if merged_state is None:
            cfg, state, _info = get_merged_state()
        else:
            cfg, state = merged_state[0], merged_state[1]
    model = PathwaysModel(cfg, kind=spec["kind"], seed=seed, retro_chunk=retro_chunk)
    if state is not None:
        model.load_merged_state(state)
    model = model.to(device)
    model.train(bool(train))
    if not train:
        for p in model.parameters():
            p.requires_grad_(False)
    return model


# ------------------------------------------------------------------- scoring
def model_eval_logprobs(model, cond, ids, retriever=None, retrieve_mode=None, gate_mode="learned",
                        seed_key=0):
    """Eval-mode next-token log-probabilities (B,T,V) float32 + aux dict."""
    spec = CONDITION_SPECS[cond]
    mode = spec["retrieve"] if retrieve_mode is None else retrieve_mode
    nh_ids = None
    rstats = None
    if model.kind == "retro" and mode != "none" and retriever is not None:
        nh_ids, rstats = retriever.retrieve(ids, mode=mode, seed_key=int(seed_key))
    elif model.kind == "retro" and mode == "none":
        nh_ids = None
    h, logits = model.forward_hidden(ids, nh_ids=nh_ids)
    aux = {"retrieve_mode": mode}
    if model.kind == "copy":
        logp, g = model.copy.log_mix_full(h, ids, model.backbone.tok_emb, logits, gate_mode=gate_mode)
        aux["gate_mean"] = float(g.mean().detach())
        aux["gate_max"] = float(g.max().detach())
    else:
        logp = torch.log_softmax(logits.float(), dim=-1)
    if rstats is not None:
        aux.update(rstats)
    return logp, aux


class FrozenScorer:
    """Frozen-v1 scorer: base rows = score_span / score_candidates / lm_block over log P(·)."""

    def __init__(self, model, cond, device, retriever=None, retrieve_mode=None, gate_mode="learned",
                 max_cache=4000):
        self.model = model
        self.cond = cond
        self.device = device
        self.retriever = retriever
        self.retrieve_mode = retrieve_mode
        self.gate_mode = gate_mode
        self.ctx = CTX
        self._last = {}
        self.max_cache = int(max_cache)
        self.gate_log = []
        self.aux_log = []

    def logp(self, ids):
        ids = [int(x) for x in ids]
        if not ids:
            raise ValueError("empty forward input")
        if len(ids) > self.ctx:
            raise ValueError(f"forward input {len(ids)} > ctx {self.ctx}")
        x = torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0)
        sk = int.from_bytes(hashlib.blake2b(
            (str(len(ids)) + ":" + ",".join(map(str, ids))).encode("utf-8"), digest_size=8).digest(),
            "little") % (2 ** 31 - 1)
        with torch.inference_mode():
            lp, aux = model_eval_logprobs(self.model, self.cond, x, self.retriever,
                                          self.retrieve_mode, self.gate_mode, seed_key=sk)
        if "gate_mean" in aux:
            self.gate_log.append(aux["gate_mean"])
        self.aux_log.append(aux)
        return lp[0].detach().float().cpu()

    def prompt_last_logp(self, pid):
        key = tuple(int(x) for x in pid)
        if key not in self._last:
            if len(self._last) > self.max_cache:
                self._last.clear()
            self._last[key] = self.logp(pid)[-1]
        return self._last[key]

    def score_span(self, pid, aid):
        pid = [int(x) for x in pid]
        aid = [int(x) for x in aid]
        seq = pid + aid[:-1]
        logp_all = self.logp(seq)
        sl = logp_all[len(pid) - 1: len(pid) - 1 + len(aid)]
        nll = float(-sum(float(sl[i, t]) for i, t in enumerate(aid)))
        am = sl.argmax(-1).tolist()
        return {"nll": nll, "n_tokens": len(aid), "nll_per_token": nll / max(len(aid), 1),
                "first_token_top1": int(bool(am) and am[0] == aid[0]),
                "span_exact_top1": int(len(am) == len(aid) and all(a == b for a, b in zip(am, aid))),
                "pred_id": int(am[0]) if am else None}

    def score_candidates(self, pid, cand_ids):
        pid = [int(x) for x in pid]
        pl = self.prompt_last_logp(pid)
        rows = []
        for cid in cand_ids:
            cid = [int(x) for x in cid]
            if len(cid) == 1:
                nll = float(-pl[cid[0]])
            else:
                seq = pid + cid[:-1]
                lp = self.logp(seq)[len(pid) - 1: len(pid) - 1 + len(cid)]
                nll = float(-sum(float(lp[i, t]) for i, t in enumerate(cid)))
            rows.append({"nll": nll, "n": len(cid), "nll_per_token": nll / len(cid)})
        best = min(range(len(rows)), key=lambda j: rows[j]["nll_per_token"])
        return rows, best


def eval_family(scorer, tasks, fam):
    rows = []
    if fam in ("cloze_open", "paraphrase"):
        for t in tasks:
            pid = gs.encode(t["prompt"])
            aid = gs.encode(t["answer"])
            r = scorer.score_span(pid, aid)
            row = {"id": t["id"], "book": t["book"], "item_id": t.get("item_id"),
                   "correct": r["span_exact_top1"], "first_token_top1": r["first_token_top1"],
                   "nll": r["nll"], "n_tokens": r["n_tokens"], "nll_per_token": r["nll_per_token"],
                   "pred_id": r["pred_id"], "gold": t.get("answer_text")}
            if fam == "paraphrase":
                row["variant"] = t.get("variant")
            rows.append(row)
    elif fam == "cloze_mc":
        for t in tasks:
            pid = gs.encode(t["prompt"])
            cids = [gs.encode(c) for c in t["candidates"]]
            ans = int(t["answer"])
            cand, best = scorer.score_candidates(pid, cids)
            rows.append({"id": t["id"], "book": t["book"], "item_id": t.get("item_id"),
                         "correct": int(best == ans), "nll": cand[ans]["nll"],
                         "n_tokens": cand[ans]["n"], "nll_per_token": cand[ans]["nll_per_token"],
                         "pred_id": best, "pred": t["candidates"][best].strip(),
                         "gold": t["candidates"][ans].strip(),
                         "choice_nll_per_token": [round(c["nll_per_token"], 5) for c in cand]})
    elif fam == "lm_block":
        for t in tasks:
            ids = [int(x) for x in t["ids"]]
            nll_sum = 0.0
            ntok = 0
            top1 = 0
            nbytes = 0
            for st in range(0, len(ids), VAL_CTX):
                win = ids[st:st + VAL_CTX]
                if len(win) < 2:
                    break
                lp = scorer.logp(win[:-1])
                tgt = win[1:]
                nll_sum += float(-sum(float(lp[i, x]) for i, x in enumerate(tgt)))
                am = lp.argmax(-1).tolist()
                top1 += int(sum(1 for a, x in zip(am, tgt) if a == x))
                ntok += len(tgt)
                nbytes += len(gs.decode(tgt).encode("utf-8"))
            rows.append({"id": t["id"], "book": t["book"], "nll": nll_sum, "n_tokens": ntok,
                         "n_bytes": nbytes, "nll_per_token": nll_sum / max(ntok, 1),
                         "bpb": nll_sum / max(nbytes, 1) / math.log(2),
                         "top1": top1 / max(ntok, 1), "top1_k": top1})
    else:
        raise ValueError(fam)
    return rows


# --------------------------------------------------------------- diagnostics
def _span_in(ids_list, span):
    n = len(span)
    if n == 0:
        return False
    return any(list(ids_list[i:i + n]) == list(span) for i in range(max(0, len(ids_list) - n + 1)))


def prompt_copy_coverage(tasks):
    """Fraction of frozen-v1 gold spans that even appear in the prompt (copyable coverage)."""
    out = {}
    for fam in ("cloze_open", "cloze_mc", "paraphrase"):
        ts = [t for t in tasks if t["family"] == fam]
        span_hit = first_hit = cand_hit = 0
        for t in ts:
            pid = gs.encode(t["prompt"])
            if fam == "cloze_mc":
                gold = gs.encode(t["candidates"][int(t["answer"])])
                cands = [gs.encode(c) for c in t["candidates"]]
                cand_hit += int(any(_span_in(pid, c) for c in cands))
            else:
                gold = gs.encode(t["answer"])
            span_hit += int(_span_in(pid, gold))
            first_hit += int(gold[0] in pid)
        d = {"n": len(ts), "gold_span_in_prompt": span_hit,
             "gold_span_in_prompt_rate": round(span_hit / max(len(ts), 1), 4),
             "gold_first_token_in_prompt": first_hit,
             "gold_first_token_in_prompt_rate": round(first_hit / max(len(ts), 1), 4)}
        if fam == "cloze_mc":
            d["any_candidate_span_in_prompt"] = cand_hit
        out[fam] = d
    # lm_block: next-token targets occurring in the 255-token input window
    ts = [t for t in tasks if t["family"] == "lm_block"]
    num = den = 0
    for t in ts:
        ids = [int(x) for x in t["ids"]]
        for st in range(0, len(ids), VAL_CTX):
            win = ids[st:st + VAL_CTX]
            if len(win) < 2:
                break
            src = set(win[:-1])
            num += sum(1 for x in win[1:] if x in src)
            den += len(win) - 1
    out["lm_block"] = {"n_blocks": len(ts), "next_token_in_window_rate": round(num / max(den, 1), 4)}
    return out


def retrieved_copy_coverage(tasks, retriever, mode="true", max_tasks=None):
    """Fraction of frozen-v1 gold spans that appear in the retrieved neighbours (C3 diagnostic)."""
    out = {}
    dev = retriever.device
    for fam in ("cloze_open", "cloze_mc", "paraphrase"):
        ts = [t for t in tasks if t["family"] == fam]
        if max_tasks:
            ts = ts[:int(max_tasks)]
        span_hit = first_hit = 0
        for i, t in enumerate(ts):
            pid = gs.encode(t["prompt"])
            gold = gs.encode(t["candidates"][int(t["answer"])]) if fam == "cloze_mc" else gs.encode(t["answer"])
            x = torch.tensor(pid, dtype=torch.long, device=dev).unsqueeze(0)
            nh, _st = retriever.retrieve(x, mode=mode, seed_key=i)
            flat = [int(v) for v in nh[0].reshape(-1).tolist()] if nh is not None else []
            span_hit += int(_span_in(flat, gold))
            first_hit += int(gold[0] in flat)
        out[fam] = {"n": len(ts), "gold_span_in_retrieved": span_hit,
                    "gold_span_in_retrieved_rate": round(span_hit / max(len(ts), 1), 4),
                    "gold_first_token_in_retrieved": first_hit,
                    "gold_first_token_in_retrieved_rate": round(first_hit / max(len(ts), 1), 4)}
    return out


# ------------------------------------------------------------ batches / loss
def build_step_batch(train_mm, win, eps, step, cond, n_rows=None):
    """Deterministic step batch: (n_rows x 256) input ids + episode loss metadata."""
    spec = CONDITION_SPECS[cond]
    rows = win["steps_data"][int(step)]
    n_rows = int(n_rows or BATCH)
    if n_rows > BATCH:
        raise ValueError(f"n_rows {n_rows} > BATCH {BATCH}")
    if spec["objective"] != "mixed":
        offs = [int(r[0]) for r in rows[:n_rows]]
        x = np.stack([np.asarray(train_mm[o:o + CTX], dtype=np.int64) for o in offs])
        offsets = np.asarray([[o, int(rows[i][1])] for i, o in enumerate(offs)], dtype=np.int64)
        return {"x": x, "ntp_rows": n_rows, "ep_rows": [], "ep_loss_pos": [], "ep_targets": [],
                "offsets": offsets, "mixed": False}
    n_ep = max(1, n_rows // 4)
    n_ntp = n_rows - n_ep
    offs = [int(r[0]) for r in rows[:n_ntp]]
    ntp = np.stack([np.asarray(train_mm[o:o + CTX], dtype=np.int64) for o in offs])
    ep_x, loss_rows, loss_pos, targets = [], [], [], []
    for j in range(n_ep):
        idx = int(step) * EPISODE_SLOTS + j
        off = int(rows[BATCH - EPISODE_SLOTS + j][0])
        ep = {"kind": int(eps["kind"][idx]), "p": int(eps["p"][idx]), "L": int(eps["L"][idx]),
              "gold": eps["gold"][idx], "ctx_pos": int(eps["ctx_pos"][idx]), "off": off}
        rg = None
        if spec["targets"] == "random":
            r = np.random.default_rng(np.random.SeedSequence([DATA_SEED, int(step), j, 7]))
            roff = int(r.integers(0, len(train_mm) - SPAN_MAX - 2))
            rg = [int(v) for v in np.asarray(train_mm[roff:roff + SPAN_MAX])]
        ex, lp, tg = make_episode(train_mm, ep, random_gold=rg)
        ep_x.append(ex)
        loss_rows += [n_ntp + j] * len(lp)
        loss_pos += [int(v) for v in lp]
        targets += [int(v) for v in tg]
    x = np.concatenate([ntp, np.stack(ep_x)], axis=0)
    offsets = np.asarray([[o, int(rows[i][1])] for i, o in enumerate(offs)], dtype=np.int64)
    return {"x": x, "ntp_rows": n_ntp, "ep_rows": loss_rows, "ep_loss_pos": loss_pos,
            "ep_targets": targets, "offsets": offsets, "mixed": True}


def _retro_neighbours(model, batch, x_in, retriever, mode, step):
    """Retrieve train-only neighbours for a training batch (q_pos/q_book from window offsets)."""
    if model.kind != "retro" or mode == "none" or retriever is None:
        return None, None
    n_rows, T_in = int(x_in.shape[0]), int(x_in.shape[1])
    nc = int(math.ceil(T_in / retriever.c))
    offs = batch.get("offsets")
    q_pos = np.full((n_rows, nc), -1, dtype=np.int64)
    q_book = np.full((n_rows, nc), -1, dtype=np.int64)
    if offs is not None:
        for r_i in range(min(len(offs), n_rows)):
            for c in range(nc):
                q_pos[r_i, c] = int(offs[r_i, 0]) + c * retriever.c
                q_book[r_i, c] = int(offs[r_i, 1])
    return retriever.retrieve(x_in, mode=mode, q_pos=q_pos, q_book=q_book, seed_key=int(step))


def forward_loss(model, cond, batch, retriever=None, step=0, device="cpu"):
    """One forward pass -> (loss, info) for a condition and a step batch (training)."""
    spec = CONDITION_SPECS[cond]
    x = torch.from_numpy(batch["x"]).to(device)
    x_in = x[:, :-1]
    y = x[:, 1:]
    nh_ids = None
    rstats = None
    if model.kind == "retro":
        mode = spec["retrieve"]
        nh_ids, rstats = _retro_neighbours(model, batch, x_in, retriever, mode, step)
    h, logits = model.forward_hidden(x_in, nh_ids=nh_ids)
    info = {}
    if rstats is not None:
        info["retrieve_top1_sim"] = rstats.get("top1_sim_mean")
    if model.kind == "copy":
        n_ntp = int(batch["ntp_rows"]) if batch.get("mixed") else int(x.shape[0])
        logp, g = model.copy.log_mix_full(h[:n_ntp], x_in[:n_ntp], model.backbone.tok_emb, logits[:n_ntp])
        ce_ntp = F.nll_loss(logp.reshape(-1, logp.shape[-1]), y[:n_ntp].reshape(-1))
        info["ce_ntp"] = round(float(ce_ntp.detach()), 5)
        info["gate_mean"] = round(float(g.mean().detach()), 5)
        if batch.get("mixed"):
            rows = torch.as_tensor(batch["ep_rows"], device=device)
            pos = torch.as_tensor(batch["ep_loss_pos"], device=device)
            tgt = torch.as_tensor(batch["ep_targets"], device=device)
            logp_ep, g_ep = model.copy.log_mix_at(h[rows, pos], x_in, rows, pos,
                                                  model.backbone.tok_emb, logits[rows, pos])
            ce_ep = F.nll_loss(logp_ep, tgt)
            loss = ce_ntp + EPISODE_BETA * ce_ep
            info["ce_ep"] = round(float(ce_ep.detach()), 5)
            info["gate_ep_mean"] = round(float(g_ep.mean().detach()), 5)
            info["n_ep_tokens"] = int(pos.numel())
        else:
            loss = ce_ntp
        info["loss"] = round(float(loss.detach()), 5)
        return loss, info
    if not batch.get("mixed"):
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1))
        info["ce_ntp"] = round(float(ce.detach()), 5)
        info["loss"] = round(float(ce.detach()), 5)
        return ce, info
    n_ntp = int(batch["ntp_rows"])
    ce_ntp = F.cross_entropy(logits[:n_ntp].reshape(-1, logits.shape[-1]).float(), y[:n_ntp].reshape(-1))
    rows = torch.as_tensor(batch["ep_rows"], device=device)
    pos = torch.as_tensor(batch["ep_loss_pos"], device=device)
    tgt = torch.as_tensor(batch["ep_targets"], device=device)
    ce_ep = F.cross_entropy(logits[rows, pos].float(), tgt)
    loss = ce_ntp + EPISODE_BETA * ce_ep
    info.update({"ce_ntp": round(float(ce_ntp.detach()), 5), "ce_ep": round(float(ce_ep.detach()), 5),
                 "n_ep_tokens": int(pos.numel()), "loss": round(float(loss.detach()), 5)})
    return loss, info


def lr_at_step(s: int) -> float:
    t = int(s) + 1
    if t <= WARMUP:
        return LR * (0.1 + 0.9 * float(t) / float(WARMUP))
    prog = min(1.0, float(s - WARMUP) / max(1.0, float(STEPS - WARMUP)))
    return LR * (LR_MIN_FRAC + (1.0 - LR_MIN_FRAC) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def save_train_ckpt(path, model, opt, state, include_opt=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "condition": state["condition"],
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "state": dict(state),
        "kind": model.kind,
    }
    if include_opt:
        payload["opt"] = opt.state_dict()
    torch.save(payload, path)


# ---------------------------------------------------------------- merge base
def merge_base_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    cfg, sd, info = compute_merged_base("cpu")
    m = PathwaysModel(cfg, kind="plain")
    m.load_merged_state(sd)
    info = dict(info)
    info["n_params"] = int(m.num_params()) if hasattr(m, "num_params") else int(m.n_params())
    info["state_sha256"] = state_sha256(sd)
    ver = {"verified_against_owncortex": False}
    try:
        from cortex_v2 import OwnCortex
        oc = OwnCortex(CKPT, device="cpu", auto_lora=True)
        mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
        dmax = 0.0
        with torch.inference_mode():
            for off in (10_000, 2_000_000, 9_000_000, 20_000_000, 31_000_000):
                ids = torch.from_numpy(np.asarray(mm[off:off + 128], dtype=np.int64)).unsqueeze(0)
                _h, lg2 = m.forward_hidden(ids)
                _h1, lg1 = oc.model.hidden_logits(ids[0])
                dmax = max(dmax, float((lg1.float() - lg2[0].float()).abs().max()))
        ver = {"verified_against_owncortex": True, "max_abs_logit_diff": dmax,
               "ok": bool(dmax < 1e-2), "n_windows": 5}
    except Exception as e:  # cortex_v2/live not present in the portable bundle
        ver = {"verified_against_owncortex": False, "error": f"{type(e).__name__}: {e}"}
    payload = {"schema": "pathways_16k_merged_base_v1", "created_utc": now_utc(),
               "config": cfg, "model": sd, "merge_info": info, "verification": ver,
               "base_reference": BASE_REFERENCE}
    torch.save(payload, MERGED_BASE)
    (ART / "merge_verify.json").write_text(json.dumps(
        {"created_utc": now_utc(), "merge_info": info, "verification": ver,
         "merged_base_sha256": sha_or_none(MERGED_BASE)}, indent=1), encoding="utf-8")
    print(f"[pw-merge] wrote {MERGED_BASE} params={info['n_params']} state_sha={info['state_sha256'][:12]} "
          f"verify={ver}", flush=True)
    return payload


# --------------------------------------------------------------------- train
def train_cmd(args):
    cond = args.condition
    if cond not in CONDITION_SPECS:
        raise ValueError(f"unknown condition {cond}")
    spec = CONDITION_SPECS[cond]
    ART.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir) if args.out_dir else (ART / cond)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device_of(args.device)
    seed_all(SEED)
    win = load_windows()
    eps = load_episodes() if spec["objective"] == "mixed" else None
    tr = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    model = build_model(cond, device, train=True)
    if model.backbone.head.weight.data_ptr() != model.backbone.tok_emb.weight.data_ptr():
        raise RuntimeError("expected tied embedding/head weights")
    retriever = Retriever.from_file(STORE_PATH, device=device) if spec["kind"] == "retro" else None
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(BETA1, BETA2), weight_decay=WD)
    p0 = [p.detach().clone() for p in model.backbone_parameters()]
    target_steps = int(args.max_steps) if args.max_steps else int(STEPS)
    state = {"condition": cond, "step": 0, "target_steps": target_steps, "completed": False,
             "history": [], "train_seconds": 0.0, "tokens_seen": 0, "seed": SEED,
             "batch": BATCH, "ctx": CTX, "lr": LR, "warmup": WARMUP, "anchor": ANCHOR,
             "episode_beta": EPISODE_BETA if spec["objective"] == "mixed" else None,
             "n_backbone_params": int(sum(p.numel() for p in model.backbone_parameters())),
             "n_added_params": int(model.n_added_params()), "spec": spec,
             "merge_info": dict(get_merged_state()[2])}
    ckpt_path = out_dir / "ckpt.pt"
    log_path = out_dir / "train_log.jsonl"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"[pw-train] resumed {cond} step={state['step']}/{state['target_steps']}", flush=True)
    if model.backbone.head.weight.data_ptr() != model.backbone.tok_emb.weight.data_ptr():
        raise RuntimeError("tied weights broken after load_state_dict")
    t0 = time.time()
    run_t0 = t0
    print(f"[pw-train] cond={cond} kind={spec['kind']} objective={spec['objective']} "
          f"target_steps={state['target_steps']} tokens/step={TOKENS_PER_STEP} "
          f"added_params={state['n_added_params']} device={device} max_seconds={args.max_seconds}",
          flush=True)
    while state["step"] < state["target_steps"]:
        if args.max_seconds and (time.time() - run_t0) >= float(args.max_seconds):
            break
        s = int(state["step"])
        batch = build_step_batch(tr, win, eps, s, cond)
        lr = lr_at_step(s)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            loss, info = forward_loss(model, cond, batch, retriever=retriever, step=s, device=device)
            anchor = ANCHOR * sum(((p - p0i) ** 2).sum() for p, p0i in zip(model.backbone_parameters(), p0))
            total = loss + anchor
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * TOKENS_PER_STEP
        if state["step"] % int(args.log_every) == 0 or state["step"] == state["target_steps"]:
            rec = {"step": state["step"], "lr": round(lr, 7), "anchor": round(float(anchor.detach()), 6),
                   "elapsed_s": round(time.time() - t0, 1), **info}
            state["history"].append(rec)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[pw-train] {cond} step={state['step']}/{state['target_steps']} "
                  f"loss={info.get('loss')} ce={info.get('ce_ntp')} ep={info.get('ce_ep')} "
                  f"({rec['elapsed_s']}s)", flush=True)
        if state["step"] % CKPT_EVERY == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            save_train_ckpt(ckpt_path, model, opt, state, include_opt=True)
            t0 = time.time()
            print(f"[pw-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    save_train_ckpt(ckpt_path, model, opt, state, include_opt=not state["completed"])
    out = {
        "created_utc": now_utc(), "condition": cond, "spec": spec,
        "completed": bool(state["completed"]), "step": int(state["step"]),
        "target_steps": int(state["target_steps"]), "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * TOKENS_PER_STEP,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(float(state["train_seconds"]), 1e-9), 1),
        "n_backbone_params": state["n_backbone_params"], "n_added_params": state["n_added_params"],
        "lr": LR, "warmup": WARMUP, "batch": BATCH, "ctx": CTX, "seed": SEED, "anchor": ANCHOR,
        "episode_beta": state.get("episode_beta"), "merge_info": state.get("merge_info"),
        "history": state["history"],
        "ckpt_sha256": sha_or_none(ckpt_path),
        "checkpoint_sha256": sha_or_none(CKPT), "sleep_lora_sha256": sha_or_none(LORA),
        "train_bin_sha256": sha_or_none(TRAIN_BIN), "windows_sha256": sha_or_none(WINDOWS_PATH),
        "episodes_sha256": sha_or_none(EPISODES_PATH), "store_sha256": sha_or_none(STORE_PATH),
    }
    (out_dir / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[pw-train] {cond} step={state['step']}/{state['target_steps']} completed={out['completed']} "
          f"tok/s={out['tok_per_s']} wrote {out_dir / 'train.json'}", flush=True)
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------ retention guard
def val_starts_grid(n_tokens: int):
    return np.clip(np.linspace(0, max(1, n_tokens - VAL_CTX - 2), VAL_EVAL_BATCHES * VAL_BATCH,
                               dtype=np.int64), 0, max(1, n_tokens - VAL_CTX - 2))


def eval_val_nll(model, spec_cond, val_mm, starts, device, retriever=None, retrieve_mode=None,
                 gate_mode="learned", chunk=VAL_EVAL_CHUNK, use_amp=True):
    model.eval()
    nll, ok, n = 0.0, 0, 0
    amp = bool(use_amp) and device.type == "cuda"
    with torch.inference_mode():
        for i in range(0, len(starts), int(chunk)):
            ss = starts[i:i + int(chunk)]
            xs = np.stack([val_mm[int(s):int(s) + VAL_CTX] for s in ss]).astype(np.int64)
            ys = np.stack([val_mm[int(s) + 1:int(s) + VAL_CTX + 1] for s in ss]).astype(np.int64)
            x = torch.from_numpy(xs).to(device)
            y = torch.from_numpy(ys).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                lp, _aux = model_eval_logprobs(model, spec_cond, x, retriever, retrieve_mode,
                                               gate_mode, seed_key=i)
            lp = lp.float()
            nll += float(-lp.gather(-1, y.unsqueeze(-1)).squeeze(-1).sum())
            ok += int((lp.argmax(-1) == y).sum())
            n += int(y.numel())
    model.train()
    return {"val_nll": nll / max(n, 1), "val_top1": ok / max(n, 1), "n_tokens": int(n)}


def guard_accept(delta: float, tol: float = GUARD_TOL) -> bool:
    return bool(float(delta) <= float(tol) + 1e-12)


def guard_cmd(args):
    cond = args.condition
    ART.mkdir(parents=True, exist_ok=True)
    GUARDS.mkdir(parents=True, exist_ok=True)
    if cond != "base" and cond not in CONDITION_SPECS:
        raise ValueError(cond)
    device = device_of(args.device)
    val = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    starts = val_starts_grid(len(val))
    if args.max_chunks:
        starts = starts[:int(args.max_chunks) * VAL_EVAL_CHUNK]
    if cond == "base":
        model = build_model("c0_ntp", device, train=False)
        spec_cond = "c0_ntp"
        retriever = None
        ckpt_sha = None
    else:
        spec_cond = cond
        ckpt_path = ART / cond / "ckpt.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not ck["state"].get("completed", False):
            raise RuntimeError(f"{cond} training not completed at step {ck['state'].get('step')}")
        model = build_model(cond, device, train=False)
        model.load_state_dict(ck["model"])
        if model.backbone.head.weight.data_ptr() != model.backbone.tok_emb.weight.data_ptr():
            raise RuntimeError("tied weights broken after load_state_dict")
        ckpt_sha = sha_or_none(ckpt_path)
        retriever = Retriever.from_file(STORE_PATH, device=device) if CONDITION_SPECS[cond]["kind"] == "retro" else None
    t0 = time.time()
    cur = eval_val_nll(model, spec_cond, val, starts, device, retriever=retriever)
    el = round(time.time() - t0, 1)
    prov = {"checkpoint_sha256": sha_or_none(CKPT), "sleep_lora_sha256": sha_or_none(LORA),
            "val_bin_sha256": sha_or_none(VAL_BIN), "val_eval_batches": VAL_EVAL_BATCHES,
            "val_batch": VAL_BATCH, "val_chunk": VAL_EVAL_CHUNK, "val_ctx": VAL_CTX,
            "n_starts": int(len(starts)), "condition_ckpt_sha256": ckpt_sha,
            "device": str(device), "amp": device.type == "cuda"}
    if cond == "base":
        base = {"created_utc": now_utc(), "condition": "base",
                "val_nll": round(cur["val_nll"], 6), "val_top1": round(cur["val_top1"], 5),
                "n_tokens": cur["n_tokens"], "elapsed_s": el, "provenance": prov}
        BASE_VAL_PATH.write_text(json.dumps(base, indent=1), encoding="utf-8")
        print(f"[pw-guard] base val_nll={base['val_nll']:.6f} top1={base['val_top1']:.4f} "
              f"n={base['n_tokens']} ({el}s) wrote {BASE_VAL_PATH}", flush=True)
        return base
    if not BASE_VAL_PATH.exists():
        raise RuntimeError("missing base_val.json; run `guard --condition base` first")
    base = json.loads(BASE_VAL_PATH.read_text(encoding="utf-8"))
    delta = cur["val_nll"] - float(base["val_nll"])
    accepted = guard_accept(delta)
    train_meta = {}
    tp = ART / cond / "train.json"
    if tp.exists():
        td = json.loads(tp.read_text(encoding="utf-8"))
        train_meta = {k: td.get(k) for k in ("step", "target_steps", "tokens_seen", "train_seconds",
                                             "tok_per_s", "n_backbone_params", "n_added_params")}
    rec = {"created_utc": now_utc(), "condition": cond, "val_nll": round(cur["val_nll"], 6),
           "val_top1": round(cur["val_top1"], 5), "base_val_nll": round(float(base["val_nll"]), 6),
           "delta_val_nll": round(float(delta), 6), "tolerance": GUARD_TOL,
           "accepted": bool(accepted), "rolled_back": bool(not accepted),
           "n_tokens": cur["n_tokens"], "elapsed_s": el, "train": train_meta, "provenance": prov}
    (GUARDS / f"guard_{cond}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    if not accepted:
        REJECTED.mkdir(parents=True, exist_ok=True)
        src = ART / cond / "ckpt.pt"
        if src.exists():
            dst = REJECTED / f"{cond}_ckpt.pt"
            if dst.exists():
                dst.unlink()
            src.replace(dst)
        print(f"[pw-guard] {cond} REJECTED delta={delta:+.6f} > {GUARD_TOL}; rolled back", flush=True)
    else:
        print(f"[pw-guard] {cond} accepted delta={delta:+.6f} val_nll={cur['val_nll']:.6f} ({el}s)", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


# ------------------------------------------------------------- frozen-v1 eval
def base_reproduction_check(base_rows):
    co, mc, pp, lb = base_rows["cloze_open"], base_rows["cloze_mc"], base_rows["paraphrase"], base_rows["lm_block"]
    obs = {"cloze_open": {"n": len(co), "correct": sum(int(r["correct"]) for r in co),
                          "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in co])), 4)},
           "cloze_mc": {"n": len(mc), "correct": sum(int(r["correct"]) for r in mc)},
           "paraphrase": {"n": len(pp), "correct": sum(int(r["correct"]) for r in pp),
                          "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in pp])), 4)}}
    nll = sum(r["nll"] for r in lb)
    nb = sum(r["n_bytes"] for r in lb)
    nt = sum(r["n_tokens"] for r in lb)
    kt = sum(r["top1_k"] for r in lb)
    obs["lm_block"] = {"n_blocks": len(lb), "bpb": round(nll / max(nb, 1) / math.log(2), 4),
                       "top1": round(kt / max(nt, 1), 4)}
    ref = BASE_REFERENCE
    checks = {
        "cloze_open_correct": obs["cloze_open"]["correct"] == ref["cloze_open"]["correct"],
        "cloze_open_nll": abs(obs["cloze_open"]["mean_nll_per_token"] - ref["cloze_open"]["mean_nll_per_token"]) <= 0.01,
        "cloze_mc_correct": obs["cloze_mc"]["correct"] == ref["cloze_mc"]["correct"],
        "paraphrase_correct": obs["paraphrase"]["correct"] == ref["paraphrase"]["correct"],
        "paraphrase_nll": abs(obs["paraphrase"]["mean_nll_per_token"] - ref["paraphrase"]["mean_nll_per_token"]) <= 0.02,
        "lm_block_bpb": abs(obs["lm_block"]["bpb"] - ref["lm_block"]["bpb"]) <= 0.001,
    }
    return {"expected": ref, "observed": obs, "checks": checks, "reproduced": bool(all(checks.values()))}


def eval_tag_name(cond, plug=None):
    return cond if not plug else f"{cond}@{plug}"


def eval_cmd(args):
    cond = args.condition
    plug = getattr(args, "plug", None)
    if cond == "base":
        if plug:
            raise ValueError("no plug-in controls for base")
    elif cond not in CONDITION_SPECS:
        raise ValueError(cond)
    if plug is not None and plug not in EVAL_PLUGS.get(cond, ()):
        raise ValueError(f"plug {plug} not defined for {cond}")
    tag = eval_tag_name(cond, plug)
    ART.mkdir(parents=True, exist_ok=True)
    EVALS.mkdir(parents=True, exist_ok=True)
    out_path = EVALS / f"eval_{tag.replace('@', '_plug_')}.json"
    if out_path.exists() and not args.force:
        d = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[pw-eval] {tag} already evaluated -> {out_path} (skip; --force to redo)", flush=True)
        return d
    tasks, _tmeta, sha_before = load_v1_tasks()
    device = device_of(args.device)
    retriever = None
    guard_info = None
    ckpt_sha = None
    if cond == "base":
        model = build_model("c0_ntp", device, train=False)
        spec_cond = "c0_ntp"
        gate_mode = "learned"
        retrieve_mode = None
        kind = "plain"
    else:
        spec_cond = cond
        spec = CONDITION_SPECS[cond]
        kind = spec["kind"]
        gp = GUARDS / f"guard_{cond}.json"
        if not gp.exists():
            raise RuntimeError(f"missing {gp}; run `guard --condition {cond}` first")
        guard_info = json.loads(gp.read_text(encoding="utf-8"))
        if not guard_info.get("accepted", False):
            print(f"[pw-eval] {cond} was rolled back by the retention guard; not evaluated", flush=True)
            return None
        ckpt_path = ART / cond / "ckpt.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not ck["state"].get("completed", False):
            raise RuntimeError(f"{cond} checkpoint not completed")
        model = build_model(cond, device, train=False)
        model.load_state_dict(ck["model"])
        if model.backbone.head.weight.data_ptr() != model.backbone.tok_emb.weight.data_ptr():
            raise RuntimeError("tied weights broken after load_state_dict")
        ckpt_sha = sha_or_none(ckpt_path)
        gate_mode = plug if plug in ("gateoff", "gate1") else "learned"
        retrieve_mode = plug if plug in ("random", "wrongbook", "none") else None
        if kind == "retro":
            retriever = Retriever.from_file(STORE_PATH, device=device)
    model.eval()
    scorer = FrozenScorer(model, spec_cond, device, retriever=retriever,
                          retrieve_mode=retrieve_mode, gate_mode=gate_mode)
    fam_rows = {}
    t0 = time.time()
    for fam in FAMILIES:
        ts = [t for t in tasks if t["family"] == fam]
        fam_rows[fam] = eval_family(scorer, ts, fam)
        if fam in ("cloze_open", "paraphrase"):
            k = sum(int(r["correct"]) for r in fam_rows[fam])
            kf = sum(int(r["first_token_top1"]) for r in fam_rows[fam])
            print(f"[pw-eval] {tag} {fam}: n={len(fam_rows[fam])} span={k} first={kf} "
                  f"nll/tok={np.mean([r['nll_per_token'] for r in fam_rows[fam]]):.4f} "
                  f"({time.time() - t0:.1f}s)", flush=True)
        elif fam == "cloze_mc":
            k = sum(int(r["correct"]) for r in fam_rows[fam])
            print(f"[pw-eval] {tag} cloze_mc: n={len(fam_rows[fam])} acc={k}/{len(fam_rows[fam])}", flush=True)
        else:
            nll = sum(r["nll"] for r in fam_rows[fam])
            nb = sum(r["n_bytes"] for r in fam_rows[fam])
            print(f"[pw-eval] {tag} lm_block: bpb={nll / max(nb, 1) / math.log(2):.4f}", flush=True)
    sha_after = verify_frozen()
    cov = {"prompt_copy_coverage": prompt_copy_coverage(tasks)}
    if retriever is not None and kind == "retro":
        rmode = retrieve_mode or CONDITION_SPECS[cond]["retrieve"]
        if rmode in ("true", "random", "wrongbook"):
            cov["retrieved_copy_coverage"] = {rmode: retrieved_copy_coverage(tasks, retriever, mode=rmode)}
    payload = {
        "schema": "pathways_16k_eval_v1", "created_utc": now_utc(), "condition": cond,
        "plug": plug, "tag": tag, "kind": kind,
        "frozen_tasks_sha256_before": sha_before, "frozen_tasks_sha256_after": sha_after,
        "frozen_tasks_ok": bool(sha_before == SUITE_SHA_EXPECTED == sha_after),
        "guard": guard_info, "families": fam_rows, "coverage": cov,
        "gate_stats": ({"mean_of_means": round(float(np.mean(scorer.gate_log)), 5) if scorer.gate_log else None,
                        "max_mean": round(float(np.max(scorer.gate_log)), 5) if scorer.gate_log else None,
                        "n_calls": len(scorer.gate_log)} if scorer.gate_log else None),
        "elapsed_seconds": round(time.time() - t0, 1),
        "provenance": {"checkpoint_sha256": sha_or_none(CKPT), "sleep_lora_sha256": sha_or_none(LORA),
                       "condition_ckpt_sha256": ckpt_sha, "tokenizer_sha256": sha_or_none(TOK_PATH),
                       "val_bin_sha256": sha_or_none(VAL_BIN), "store_sha256": sha_or_none(STORE_PATH),
                       "merged_base_sha256": sha_or_none(MERGED_BASE),
                       "tasks_meta_sha256": sha_or_none(TASKS_META_PATH),
                       "device": str(device), "compile": None},
    }
    if cond == "base":
        payload["base_reproduction"] = base_reproduction_check(fam_rows)
        payload["base_reproduced"] = bool(payload["base_reproduction"]["reproduced"])
        print(f"[pw-eval] base reproduced={payload['base_reproduced']} "
              f"obs={payload['base_reproduction']['observed']}", flush=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[pw-eval] wrote {out_path} elapsed={payload['elapsed_seconds']}s", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if cond == "base" and getattr(args, "require_base", False) and not payload["base_reproduced"]:
        raise SystemExit("base reproduction check failed")
    return payload


# ------------------------------------------------------------- smoke / sanity
def smoke_cmd(args):
    cond = args.condition
    spec = CONDITION_SPECS[cond]
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    device = device_of(args.device)
    seed_all(SEED)
    win = load_windows()
    eps = load_episodes() if spec["objective"] == "mixed" else None
    tr = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    t0 = time.time()
    model = build_model(cond, device, train=True)
    retriever = None
    if spec["kind"] == "retro":
        _bd, boundaries = load_boundaries()
        retriever = Retriever.from_train_array(np.asarray(tr[:400_000]), boundaries, device=device, stride=128)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(BETA1, BETA2), weight_decay=WD)
    p0 = [p.detach().clone() for p in model.backbone_parameters()]
    n_rows = int(args.batch_size or 2)
    steps = int(args.max_steps or 2)
    hist = []
    for s in range(steps):
        batch = build_step_batch(tr, win, eps, s, cond, n_rows=n_rows)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, info = forward_loss(model, cond, batch, retriever=retriever, step=s, device=device)
            anchor = ANCHOR * sum(((p - p0i) ** 2).sum() for p, p0i in zip(model.backbone_parameters(), p0))
        (loss + anchor).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        hist.append({"step": s + 1, "loss_total": round(float((loss + anchor).detach()), 5), **info})
    peak = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
    ok = all(np.isfinite(h["loss_total"]) for h in hist)
    payload = {"schema": "pathways_16k_smoke_v1", "created_utc": now_utc(), "condition": cond,
               "spec": spec, "batch_rows": n_rows, "steps": steps, "device": str(device),
               "n_backbone_params": int(sum(p.numel() for p in model.backbone_parameters())),
               "n_added_params": int(model.n_added_params()),
               "elapsed_s": round(time.time() - t0, 2),
               "peak_vram_mb": round(peak, 1), "finite": bool(ok), "history": hist,
               "provenance": {"merged_base_sha256": sha_or_none(MERGED_BASE),
                              "windows_sha256": sha_or_none(WINDOWS_PATH),
                              "episodes_sha256": sha_or_none(EPISODES_PATH)}}
    p = SMOKE_DIR / f"smoke_{cond}.json"
    p.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[pw-smoke] {cond} steps={steps} rows={n_rows} loss={[h['loss_total'] for h in hist]} "
          f"peak_vram={payload['peak_vram_mb']}MB finite={ok} ({payload['elapsed_s']}s) -> {p}", flush=True)
    if not ok:
        raise SystemExit("non-finite smoke loss")
    return payload


def _build_tiny_batch(train_arr, cond, step, rng, cfg, batch=2):
    spec = CONDITION_SPECS[cond]
    ctx = int(cfg["ctx"])
    n = min(len(train_arr), 200_000) - ctx - 4
    offs = [int(rng.integers(0, n)) for _ in range(batch)]
    x = np.stack([np.asarray(train_arr[o:o + ctx], dtype=np.int64) for o in offs])
    if spec["objective"] != "mixed":
        return {"x": x, "ntp_rows": batch, "ep_rows": [], "ep_loss_pos": [], "ep_targets": [],
                "offsets": np.asarray([[o, 0] for o in offs], dtype=np.int64), "mixed": False}
    n_ep = max(1, batch // 4)
    n_ntp = batch - n_ep
    ep_rows, ep_pos, ep_tg = [], [], []
    xs = [x[i].copy() for i in range(batch)]
    for j in range(n_ep):
        r = n_ntp + j
        clean = x[r].copy()
        L = int(rng.integers(1, 4))
        p = int(rng.integers(4, ctx - L - 1))
        gold = [int(v) for v in clean[p:p + L]]
        if spec["targets"] == "random":
            roff = int(rng.integers(0, n))
            gold = [int(v) for v in np.asarray(train_arr[roff:roff + L])]
        xs[r][p:p + L] = SENTINEL_ID
        ep_rows += [r] * L
        ep_pos += [p + i - 1 for i in range(L)]
        ep_tg += gold
    return {"x": np.stack(xs), "ntp_rows": n_ntp, "ep_rows": ep_rows, "ep_loss_pos": ep_pos,
            "ep_targets": ep_tg, "offsets": np.asarray([[o, 0] for o in offs], dtype=np.int64),
            "mixed": True}


def sanity_cmd(args):
    """Tiny random-init model, a few steps: loss must decrease for each condition."""
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    device = device_of(args.device)
    tr = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    conds = [c.strip() for c in (args.conditions or ",".join(CONDITIONS)).split(",") if c.strip()]
    steps = int(args.steps or 40)
    out = {}
    for cond in conds:
        spec = CONDITION_SPECS[cond]
        seed_all(SEED)
        rng = np.random.default_rng(SEED + 31)
        model = build_model(cond, device, train=True, tiny_cfg=TINY_CFG)
        retriever = None
        if spec["kind"] == "retro":
            _bd, boundaries = load_boundaries()
            retriever = Retriever.from_train_array(np.asarray(tr[:200_000]), boundaries, device=device,
                                                   stride=256, exclude=1024)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(BETA1, BETA2), weight_decay=0.0)
        p0 = [p.detach().clone() for p in model.backbone_parameters()]
        losses = []
        t0 = time.time()
        for s in range(steps):
            batch = _build_tiny_batch(tr, cond, s, rng, TINY_CFG, batch=2)
            opt.zero_grad(set_to_none=True)
            loss, info = forward_loss(model, cond, batch, retriever=retriever, step=s, device=device)
            anchor = ANCHOR * sum(((p - p0i) ** 2).sum() for p, p0i in zip(model.backbone_parameters(), p0))
            (loss + anchor).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            losses.append(float(loss.detach()))
        first = float(np.mean(losses[:5]))
        last = float(np.mean(losses[-5:]))
        decreased = bool(last < first - 0.05 and np.isfinite(losses).all())
        out[cond] = {"steps": steps, "first5_mean": round(first, 4), "last5_mean": round(last, 4),
                     "decreased": decreased, "params": model.n_params(),
                     "added_params": model.n_added_params(), "elapsed_s": round(time.time() - t0, 2)}
        print(f"[pw-sanity] {cond}: first5={first:.4f} last5={last:.4f} decreased={decreased} "
              f"params={model.n_params()} added={model.n_added_params()} ({out[cond]['elapsed_s']}s)",
              flush=True)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    payload = {"schema": "pathways_16k_sanity_v1", "created_utc": now_utc(), "tiny_cfg": TINY_CFG,
               "lr": 1e-3, "device": str(device), "conditions": out,
               "all_decreased": bool(all(v["decreased"] for v in out.values()))}
    p = SMOKE_DIR / "sanity.json"
    p.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[pw-sanity] wrote {p} all_decreased={payload['all_decreased']}", flush=True)
    if not payload["all_decreased"]:
        raise SystemExit("tiny sanity loss did not decrease for some condition")
    return payload


# -------------------------------------------------------------------- stats
def summarize_family_rows(rows, fam):
    n = len(rows)
    k = sum(int(r["correct"]) for r in rows)
    acc = k / max(n, 1)
    nll = float(np.mean([r["nll_per_token"] for r in rows])) if rows else 0.0
    out = {"n": n, "correct": int(k), "acc": round(acc, 4), "wilson": gs.wilson(k, n),
           "mean_nll_per_token": round(nll, 4), "mde_vs_base_pp": gs.mde_pp(acc, n)}
    if fam in ("cloze_open", "paraphrase"):
        ft = sum(int(r.get("first_token_top1") or 0) for r in rows)
        out["first_token_top1"] = int(ft)
        out["first_token_acc"] = round(ft / max(n, 1), 4)
        out["first_token_wilson"] = gs.wilson(ft, n)
    pb = {}
    for b in sorted({str(r["book"]) for r in rows}):
        rs = [r for r in rows if str(r["book"]) == b]
        pb[b] = {"n": len(rs), "correct": int(sum(int(r["correct"]) for r in rs)),
                 "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rs])), 4)}
    out["per_book"] = pb
    if fam in ("cloze_open", "paraphrase"):
        out["answer_len_split"] = {}
        for key, cond_fn in (("1", lambda r: int(r["n_tokens"]) == 1), ("2-3", lambda r: int(r["n_tokens"]) > 1)):
            rs = [r for r in rows if cond_fn(r)]
            if rs:
                out["answer_len_split"][key] = {"n": len(rs), "correct": int(sum(int(r["correct"]) for r in rs)),
                                                "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rs])), 4)}
    return out


def summarize_lm_block(rows):
    nll = sum(r["nll"] for r in rows)
    ntok = sum(r["n_tokens"] for r in rows)
    nbytes = sum(r["n_bytes"] for r in rows)
    ktop = sum(r["top1_k"] for r in rows)
    per_book = {}
    for b in sorted({r["book"] for r in rows}):
        rs = [r for r in rows if r["book"] == b]
        per_book[b] = {"bpb": round(sum(r["nll"] for r in rs) / max(sum(r["n_bytes"] for r in rs), 1) / math.log(2), 4),
                       "top1": round(sum(r["top1_k"] for r in rs) / max(sum(r["n_tokens"] for r in rs), 1), 4)}
    return {"n_blocks": len(rows), "n_tokens": int(ntok), "n_bytes": int(nbytes),
            "bpb": round(nll / max(nbytes, 1) / math.log(2), 4),
            "nll_per_token": round(nll / max(ntok, 1), 4),
            "top1": round(ktop / max(ntok, 1), 4), "top1_wilson": gs.wilson(ktop, ntok),
            "per_book": per_book}


def _paired_triplets(rows_a, rows_b, field):
    mb = {r["id"]: r for r in rows_b}
    out = []
    for r in rows_a:
        rb = mb.get(r["id"])
        if rb is None or r.get(field) is None or rb.get(field) is None:
            continue
        out.append((str(r["book"]), float(r[field]), float(rb[field])))
    return out


def paired_continuous_test(rows_a, rows_b, field="nll_per_token", n_boot=4000, seed=1234):
    """Paired mean difference (a - b) with task & book-cluster bootstrap CIs + sign-flip p."""
    trip = _paired_triplets(rows_a, rows_b, field)
    n = len(trip)
    if n == 0:
        return {"n": 0, "error": "no paired rows"}
    diffs = np.asarray([a - b for _, a, b in trip], dtype=float)
    mean_diff = float(diffs.mean())
    books = sorted({t[0] for t in trip})
    G = len(books)
    by_book = {bk: [a - b for cl, a, b in trip if cl == bk] for bk in books}
    rng = random.Random(seed)
    task_b, cl_b = [], []
    for _ in range(int(n_boot)):
        idx = [rng.randrange(n) for _ in range(n)]
        task_b.append(float(diffs[idx].mean()))
        samp = [books[rng.randrange(G)] for _ in range(G)]
        vals = []
        for bk in samp:
            vals.extend(by_book[bk])
        cl_b.append(float(np.mean(vals)))
    task_b.sort(); cl_b.sort()
    per_book = {bk: round(float(np.mean(v)), 5) for bk, v in by_book.items()}
    p_sign = sc.cluster_signflip_exact([float(np.mean(by_book[bk])) for bk in books])
    return {
        "n": n, "n_clusters": G, "field": field, "mean_diff": round(mean_diff, 5),
        "task_bootstrap_ci": [round(float(np.quantile(task_b, 0.025)), 5), round(float(np.quantile(task_b, 0.975)), 5)],
        "cluster_bootstrap_ci": [round(float(np.quantile(cl_b, 0.025)), 5), round(float(np.quantile(cl_b, 0.975)), 5)],
        "cluster_signflip_exact_p": None if p_sign is None else round(p_sign, 6),
        "per_book": per_book,
    }


def compare_rows(rows_a, rows_b, fam, n_boot=4000):
    out = {"top1": sc.paired_primary_test(rows_a, rows_b, field="correct", n_boot=n_boot),
           "nll": paired_continuous_test(rows_a, rows_b, "nll_per_token", n_boot=n_boot)}
    if fam in ("cloze_open", "paraphrase"):
        out["first_token"] = sc.paired_primary_test(rows_a, rows_b, field="first_token_top1", n_boot=n_boot)
    if fam == "lm_block":
        out["bpb"] = paired_continuous_test(rows_a, rows_b, "bpb", n_boot=n_boot)
    return out


def _bar_for(arm, prim_cmp, cont_cmp, plug_cmp, guard):
    if arm not in prim_cmp:
        reason = "not_evaluated"
        if guard and guard.get("rolled_back"):
            reason = "rolled_back_retention_failed"
        return {"evaluated": False, "reason": reason, "verdict": "not_evaluated"}
    c = prim_cmp[arm]
    t = c["top1"]; nll = c["nll"]
    ci = t["cluster_bootstrap_pooled_ci_pp"]
    top1_ci = bool(ci[0] > 0)
    holm_p = float(c.get("mcnemar_holm_p", t["mcnemar_exact_p"]))
    top1_sig = bool(holm_p < 0.05)
    label = "cleared" if (top1_ci and top1_sig) else ("marginal" if (top1_ci != top1_sig) else "not_cleared")
    nll_gain = bool(nll["cluster_bootstrap_ci"][1] < 0 and nll["task_bootstrap_ci"][1] < 0)
    cspec = {}
    for ctrl in ARM_CONTROLS[arm]:
        cc = cont_cmp.get((arm, ctrl))
        if cc is None:
            cspec[ctrl] = {"evaluated": False}
            continue
        cspec[ctrl] = {"top1_cluster_ci_pp": cc["top1"]["cluster_bootstrap_pooled_ci_pp"],
                       "top1_mcnemar_p": cc["top1"]["mcnemar_exact_p"],
                       "top1_holm_p": cc.get("mcnemar_holm_p"),
                       "nll_cluster_ci": cc["nll"]["cluster_bootstrap_ci"],
                       "nll_task_ci": cc["nll"]["task_bootstrap_ci"],
                       "nll_better": bool(cc["nll"]["cluster_bootstrap_ci"][1] < 0),
                       "top1_better": bool(cc["top1"]["cluster_bootstrap_pooled_ci_pp"][0] > 0)}
    prim_ctrl = ARM_PRIMARY_CONTROL[arm]
    pc = cspec.get(prim_ctrl, {})
    content_ok = bool(pc.get("top1_better") and pc.get("nll_better")
                      and all(v.get("nll_better", False) for v in cspec.values()))
    plug_detail = {}
    for plug, cc in (plug_cmp or {}).items():
        plug_detail[plug] = {"nll_cluster_ci": cc["nll"]["cluster_bootstrap_ci"],
                             "nll_better": bool(cc["nll"]["cluster_bootstrap_ci"][1] < 0),
                             "top1_cluster_ci_pp": cc["top1"]["cluster_bootstrap_pooled_ci_pp"]}
    plug_ok = all(v["nll_better"] for v in plug_detail.values()) if plug_detail else None
    retention = bool(guard.get("accepted", False))
    bar = {"top1_ci_excluding_0": top1_ci, "top1_mcnemar_exact_p": t["mcnemar_exact_p"],
           "top1_mcnemar_holm_p": round(holm_p, 6), "top1_mcnemar_holm_sig": top1_sig,
           "top1_label": label, "top1_cluster_ci_pp": ci, "top1_task_ci_pp": t["task_bootstrap_ci_pp"],
           "top1_cluster_signflip_p": t["cluster_signflip_exact_p"],
           "top1_discordant_b_c": [t["discordant_b_a_only"], t["discordant_c_b_only"]],
           "nll_gain": nll_gain, "nll_cluster_ci": nll["cluster_bootstrap_ci"],
           "nll_task_ci": nll["task_bootstrap_ci"], "nll_cluster_signflip_p": nll["cluster_signflip_exact_p"],
           "content_specific": content_ok, "content_specific_checks": cspec,
           "plug_in_checks": plug_detail, "plug_in_consistent": plug_ok,
           "retention_ok": retention, "retention_delta_val_nll": guard.get("delta_val_nll")}
    bar["all"] = bool(top1_ci and top1_sig and nll_gain and content_ok and retention
                      and (plug_ok if plug_ok is not None else True))
    if bar["all"]:
        verdict = "positive_cleared_bar"
    elif label == "marginal":
        verdict = "marginal"
    else:
        verdict = "honest_negative_not_cleared"
    return {"evaluated": True, "bar": bar, "verdict": verdict}


def write_results_md(res):
    L = []
    L.append("# Integrated pathways pilot (16k continued training) — results\n")
    L.append(f"Generated {res['created_utc']} · card `t_d4b2ea2b` · protocol `pathways_16k_protocol.md`\n")
    br = res["base_reproduction"]
    L.append("## Base reproduction (merged 16k cortex on frozen v1)\n")
    L.append(f"- reproduced: **{br['reproduced']}** · checks: {br['checks']}")
    L.append(f"- observed: {json.dumps(br['observed'])}\n")
    L.append("## Dose / optimisation (identical across conditions)\n")
    L.append(f"- {res['setup']['steps']} steps x {res['setup']['batch']} x {res['setup']['ctx']} = "
             f"{res['setup']['tokens_total']:,} tokens ({res['setup']['pct_of_base_budget']:.1f}% of base budget) · "
             f"lr {res['setup']['lr']} · anchor {res['setup']['anchor']} · seed {res['setup']['seed']} · "
             f"frozen v1 sha verified before/after: {res['protocol']['frozen_tasks_ok']}\n")
    L.append("## Conditions (frozen v1)\n")
    L.append("| condition | open k/144 | open NLL | first-tok | MC k/144 | paraphrase k/144 | lm_block BPB | val ΔNLL | guard | added params |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for tag in res["condition_order"]:
        s = res["summaries"].get(tag)
        if not s:
            continue
        g = res["guards"].get(tag.replace("@", ""), {})
        d = g.get("delta_val_nll")
        L.append(f"| {tag} | {s['cloze_open']['correct']}/144 | {s['cloze_open']['mean_nll_per_token']:.4f} | "
                 f"{s['cloze_open']['first_token_top1']}/144 | {s['cloze_mc']['correct']}/144 | "
                 f"{s['paraphrase']['correct']}/144 | {s['lm_block']['bpb']:.4f} | "
                 f"{(f'{d:+.4f}' if isinstance(d, (int, float)) else '—')} | "
                 f"{(g.get('accepted') if g else '—')} | {res['added_params'].get(tag, '—')} |")
    L.append("")
    L.append("## Primary family: cloze_open, arm vs matched C0 (Holm m=3)\n")
    L.append("| comparison | top-1 diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | sign-flip p | NLL diff | NLL cluster CI |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for name, c in res["comparisons_primary"].items():
        t = c["top1"]; n = c["nll"]
        L.append(f"| {name} vs c0_ntp | {t['diff_pp']:+.2f} | {t['cluster_bootstrap_pooled_ci_pp']} | "
                 f"{t['task_bootstrap_ci_pp']} | {t['mcnemar_exact_p']} | {c.get('mcnemar_holm_p', t['mcnemar_exact_p'])} | "
                 f"{t['cluster_signflip_exact_p']} | {n['mean_diff']:+.4f} | {n['cluster_bootstrap_ci']} |")
    L.append("")
    L.append("## Content-specific controls (frozen v1 cloze_open)\n")
    L.append("| pair | top-1 diff pp | cluster CI pp | McNemar p | Holm p | NLL diff | NLL cluster CI |")
    L.append("|---|---|---|---|---|---|---|")
    for name, c in res["comparisons_content"].items():
        t = c["top1"]; n = c["nll"]
        L.append(f"| {name} | {t['diff_pp']:+.2f} | {t['cluster_bootstrap_pooled_ci_pp']} | {t['mcnemar_exact_p']} | "
                 f"{c.get('mcnemar_holm_p', '—')} | {n['mean_diff']:+.4f} | {n['cluster_bootstrap_ci']} |")
    L.append("")
    if res.get("comparisons_plug"):
        L.append("## Eval-time plug-in controls (same checkpoint, different gate/retrieval at eval)\n")
        L.append("| plug-in vs trained mode | top-1 diff pp | cluster CI pp | McNemar p | NLL diff | NLL cluster CI |")
        L.append("|---|---|---|---|---|---|")
        for name, c in res["comparisons_plug"].items():
            t = c["top1"]; n = c["nll"]
            L.append(f"| {name} | {t['diff_pp']:+.2f} | {t['cluster_bootstrap_pooled_ci_pp']} | {t['mcnemar_exact_p']} | "
                     f"{n['mean_diff']:+.4f} | {n['cluster_bootstrap_ci']} |")
        L.append("")
    L.append("## Pre-registered bars\n")
    L.append("| arm | top-1 CI>0 | McNemar Holm p<.05 | label | NLL gain | content-specific | plug-in consistent | retention | bar |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        b = res["bars"].get(arm, {})
        if not b.get("evaluated"):
            L.append(f"| {arm} | — | — | — | — | — | — | — | {b.get('verdict')} |")
            continue
        bb = b["bar"]
        L.append(f"| {arm} | {bb['top1_ci_excluding_0']} | {bb['top1_mcnemar_holm_sig']} | {bb['top1_label']} | "
                 f"{bb['nll_gain']} | {bb['content_specific']} | {bb['plug_in_consistent']} | "
                 f"{bb['retention_ok']} | **{b['verdict']}** |")
    L.append("")
    cov = res.get("coverage", {})
    if cov:
        L.append("## Copyable / retrievable coverage diagnostics (pre-claim)\n")
        L.append("```json")
        L.append(json.dumps(cov, indent=1))
        L.append("```\n")
    L.append("## Verdict\n")
    L.append(f"- any arm cleared: **{res['verdict']['any_arm_cleared']}** · "
             f"v2 evaluated: {res['verdict']['v2_evaluated']} · v2 eligible: {res['verdict']['v2_eligible']}")
    L.append(f"- summary: {res['verdict']['summary']}\n")
    L.append("## Reproduce / download\n")
    L.append("- rental: `bash rental_pathways_run.sh` (see `PATHWAYS_RUNBOOK.md`)")
    L.append("- local check: `python3.13 -m unittest tests.test_pathways_16k -v`\n")
    Path(OUT_MD).write_text("\n".join(L) + "\n", encoding="utf-8")
    return OUT_MD


def summarize_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    tasks, _meta, sha_before = load_v1_tasks()
    evals = {}
    for p in sorted(EVALS.glob("eval_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d.get("frozen_tasks_ok", False):
            raise RuntimeError(f"eval {p} has bad frozen tasks sha")
        evals[d["tag"]] = d
    if "base" not in evals:
        raise RuntimeError("missing base eval")
    sha_after = verify_frozen()
    guards = {}
    for p in sorted(GUARDS.glob("guard_*.json")):
        gd = json.loads(p.read_text(encoding="utf-8"))
        guards[gd["condition"]] = gd
    base_val = json.loads(BASE_VAL_PATH.read_text(encoding="utf-8")) if BASE_VAL_PATH.exists() else {}
    trains = {}
    for cond in CONDITIONS:
        tp = ART / cond / "train.json"
        if tp.exists():
            trains[cond] = json.loads(tp.read_text(encoding="utf-8"))

    base_rep = base_reproduction_check(evals["base"]["families"])

    # summaries (no rows) + rows dump
    summaries, eval_rows, coverage, gate_stats, added_params = {}, {}, {}, {}, {}
    for tag, d in evals.items():
        summaries[tag] = {}
        eval_rows[tag] = {}
        for fam in FAMILIES:
            rows = d["families"][fam]
            eval_rows[tag][fam] = rows
            summaries[tag][fam] = summarize_lm_block(rows) if fam == "lm_block" else summarize_family_rows(rows, fam)
        if d.get("coverage"):
            coverage[tag] = d["coverage"]
        if d.get("gate_stats"):
            gate_stats[tag] = d["gate_stats"]
        c = d["condition"].replace("@", "")
        if c in trains:
            added_params[tag] = trains[c].get("n_added_params")

    def rows_of(tag, fam):
        return eval_rows[tag].get(fam, [])

    # comparisons vs c0_ntp (descriptive for every evaluated condition, all families)
    comparisons_vs_c0 = {}
    for tag in evals:
        if tag in ("base", "c0_ntp") or "c0_ntp" not in eval_rows:
            continue
        comparisons_vs_c0[tag] = {}
        for fam in FAMILIES:
            if rows_of("c0_ntp", fam) and rows_of(tag, fam):
                comparisons_vs_c0[tag][fam] = compare_rows(rows_of(tag, fam), rows_of("c0_ntp", fam), fam)

    # primary family (Holm m=3): arms vs c0_ntp on cloze_open top-1
    comparisons_primary = {}
    for arm in ARMS:
        if arm in eval_rows and "cloze_open" in eval_rows[arm] and "c0_ntp" in eval_rows:
            comparisons_primary[arm] = compare_rows(rows_of(arm, "cloze_open"),
                                                    rows_of("c0_ntp", "cloze_open"), "cloze_open")
    arms_present = [a for a in ARMS if a in comparisons_primary]
    if arms_present:
        adj = sc.holm([comparisons_primary[a]["top1"]["mcnemar_exact_p"] for a in arms_present])
        for a, p in zip(arms_present, adj):
            comparisons_primary[a]["mcnemar_holm_p"] = round(float(p), 6)

    # content-specific family (Holm m=5)
    cont_pairs = [("c1_objective", "c1_randomspan"), ("c2_copy", "c2_shuffled"),
                  ("c3_retro", "c3_random"), ("c3_retro", "c3_wrongbook"), ("c3_retro", "c3_noretrieval")]
    comparisons_content, cont_cmp_map = {}, {}
    present_pairs = []
    for arm, ctrl in cont_pairs:
        if arm in eval_rows and ctrl in eval_rows and rows_of(arm, "cloze_open") and rows_of(ctrl, "cloze_open"):
            name = f"{arm} vs {ctrl}"
            comparisons_content[name] = compare_rows(rows_of(arm, "cloze_open"), rows_of(ctrl, "cloze_open"), "cloze_open")
            cont_cmp_map[(arm, ctrl)] = comparisons_content[name]
            present_pairs.append(name)
    if present_pairs:
        adj = sc.holm([comparisons_content[n]["top1"]["mcnemar_exact_p"] for n in present_pairs])
        for n, p in zip(present_pairs, adj):
            comparisons_content[n]["mcnemar_holm_p"] = round(float(p), 6)
            arm, ctrl = n.split(" vs ")
            cont_cmp_map[(arm, ctrl)]["mcnemar_holm_p"] = round(float(p), 6)

    # plug-in comparisons (trained mode minus plug-in mode, cloze_open): positive means trained mode better
    comparisons_plug, plug_cmp_map = {}, {}
    for cond, plugs in EVAL_PLUGS.items():
        plug_cmp_map[cond] = {}
        for plug in plugs:
            ptag = f"{cond}@{plug}"
            if cond in eval_rows and ptag in eval_rows:
                name = f"{cond} (trained) vs {ptag}"
                comparisons_plug[name] = compare_rows(rows_of(cond, "cloze_open"), rows_of(ptag, "cloze_open"), "cloze_open")
                plug_cmp_map[cond][plug] = comparisons_plug[name]

    bars = {}
    for arm in ARMS:
        bars[arm] = _bar_for(arm, comparisons_primary, cont_cmp_map, plug_cmp_map.get(arm), guards.get(arm, {}))
    any_cleared = any(b.get("verdict") == "positive_cleared_bar" for b in bars.values())
    v2_evaluated = any(tag.startswith("v2") or "v2" in tag for tag in evals)

    cond_order = ["base"] + [c for c in RUN_ORDER if c in evals] + sorted(t for t in evals if t.startswith("c") and "@" in t)
    res = {
        "schema": "pathways_16k_results_v1", "created_utc": now_utc(), "card": "t_d4b2ea2b",
        "protocol": {"frozen_v1_sha256_before": sha_before, "frozen_v1_sha256_after": sha_after,
                     "frozen_tasks_ok": bool(sha_before == SUITE_SHA_EXPECTED == sha_after),
                     "suite_sha_expected": SUITE_SHA_EXPECTED, "v2_tasks_read": False, "v2_sha": V2_SHA_EXPECTED},
        "setup": {"steps": STEPS, "batch": BATCH, "ctx": CTX, "tokens_total": TOKENS_TOTAL,
                  "tokens_per_step": TOKENS_PER_STEP, "pct_of_base_budget": round(100.0 * TOKENS_TOTAL / BASE_BUDGET_TOKENS, 2),
                  "lr": LR, "warmup": WARMUP, "anchor": ANCHOR, "episode_beta": EPISODE_BETA,
                  "episode_slots": EPISODE_SLOTS, "sentinel_id": SENTINEL_ID, "seed": SEED,
                  "guard_tol": GUARD_TOL, "retro_chunk": RETRO_CHUNK, "retro_nb": RETRO_NB,
                  "store_stride": STORE_STRIDE, "hash_dim": HASH_DIM, "copy_rank": COPY_RANK},
        "base_reproduction": base_rep,
        "condition_order": cond_order,
        "summaries": summaries, "added_params": added_params,
        "guards": guards, "base_val": base_val, "train": {c: {k: trains[c].get(k) for k in
            ("completed", "step", "target_steps", "tokens_seen", "train_seconds", "tok_per_s",
             "n_backbone_params", "n_added_params", "ckpt_sha256", "spec")} for c in trains},
        "comparisons_vs_c0": comparisons_vs_c0,
        "comparisons_primary": {f"{a} vs c0_ntp": c for a, c in comparisons_primary.items()},
        "comparisons_content": comparisons_content,
        "comparisons_plug": comparisons_plug,
        "bars": bars, "coverage": coverage, "gate_stats": gate_stats,
        "verdict": {"any_arm_cleared": bool(any_cleared), "v2_evaluated": bool(v2_evaluated),
                    "v2_eligible": bool(any_cleared),
                    "summary": ("; ".join(f"{a}: {bars[a].get('verdict')}" for a in ARMS)
                                + (" — v1 bar cleared, v2 replication is the next step (not run here)"
                                   if any_cleared else " — no arm cleared the pre-registered v1 bar (honest negative; v2 not run)"))},
        "eval_rows": eval_rows,
        "reproduce": ["python3.13 pathways_16k.py windows", "python3.13 pathways_16k.py leakage",
                      "python3.13 pathways_16k.py episodes", "python3.13 pathways_16k.py store",
                      "python3.13 pathways_16k.py merge-base", "python3.13 pathways_16k.py eval --condition base",
                      "python3.13 pathways_16k.py guard --condition base"] +
                     [f"python3.13 pathways_16k.py train --condition {c} --resume" for c in RUN_ORDER] +
                     [f"python3.13 pathways_16k.py guard --condition {c}" for c in RUN_ORDER] +
                     [f"python3.13 pathways_16k.py eval --condition {c}" for c in RUN_ORDER] +
                     [f"python3.13 pathways_16k.py eval --condition {c} --plug {p}" for c, ps in EVAL_PLUGS.items() for p in ps] +
                     ["python3.13 pathways_16k.py summarize", "python3.13 -m unittest tests.test_pathways_16k -v"],
    }
    OUT_JSON.write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = write_results_md(res)
    print(f"[pw-sum] wrote {OUT_JSON} and {md}", flush=True)
    for a in ARMS:
        print(f"[pw-sum] {a}: {bars[a].get('verdict')}", flush=True)
    return res


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Integrated pathways pilot (16k continued)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("windows"); p.add_argument("--steps", type=int, default=None); p.set_defaults(fn=windows_cmd)
    p = sub.add_parser("leakage"); p.set_defaults(fn=leakage_cmd)
    p = sub.add_parser("episodes"); p.set_defaults(fn=episodes_cmd)
    p = sub.add_parser("store"); p.set_defaults(fn=store_cmd)
    p = sub.add_parser("merge-base"); p.set_defaults(fn=merge_base_cmd)

    p = sub.add_parser("train")
    p.add_argument("--condition", choices=list(CONDITIONS), required=True)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default=None)
    p.set_defaults(fn=train_cmd)

    p = sub.add_parser("guard")
    p.add_argument("--condition", choices=["base"] + list(CONDITIONS), required=True)
    p.add_argument("--max-chunks", type=int, default=None)
    p.add_argument("--device", default=None)
    p.set_defaults(fn=guard_cmd)

    p = sub.add_parser("eval")
    p.add_argument("--condition", choices=["base"] + list(CONDITIONS), required=True)
    p.add_argument("--plug", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--require-base", action="store_true")
    p.add_argument("--device", default=None)
    p.set_defaults(fn=eval_cmd)

    p = sub.add_parser("summarize"); p.set_defaults(fn=summarize_cmd)

    p = sub.add_parser("smoke")
    p.add_argument("--condition", choices=list(CONDITIONS), required=True)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=2)
    p.add_argument("--device", default=None)
    p.set_defaults(fn=smoke_cmd)

    p = sub.add_parser("sanity")
    p.add_argument("--conditions", default=None)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--device", default=None)
    p.set_defaults(fn=sanity_cmd)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    main()



