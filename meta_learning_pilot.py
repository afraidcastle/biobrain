#!/usr/bin/env python3
"""meta_learning_pilot.py — episodic first-order MAML readout head pilot (card t_ee4b5ba4).

Pre-registered protocol: `meta_learning_pilot_protocol.md`.

Arm A: a small readout head (512x512 + bias, 262,656 params) on top of the frozen
16k GELU cortex (runs/abl_16k_fullkv_gelu_full/best.pt, sleep LoRA loaded by default):

    head_logits(h) = ((h @ (I + dA)) + b) @ E^T
                   = base_logits(h) + (h @ dA + b) @ E^T

Inner loop: k=3 SGD steps on support (last K=32 causal prompt positions, targets p_{t+1}).
Outer loop: first-order MAML over train-only meta-episodes mined from
corpus_v2/v2_16k/train.bin (query = next content word after a 20-180 token prompt).
Evaluation: frozen general-semantics suite v1 (read-only, sha-verified) with honest
baselines/controls (base LM, static head, random-init + inner loop, blank support,
shuffled support, wrong-book support). Cortex weights never change (retention 0).

Subcommands:
  boundaries   recompute train-book token boundaries from corpus_v2/meta.json (CPU, cached)
  prepare      mine train-only episodes, leakage check, cache hidden states/logits (GPU)
  probe-lr     train-only support-loss diagnostics to select lr_inner from the grid
  train        meta/static head training (resumable, capped wall clock per run)
  cache-eval   frozen v1 forward cache + base condition rows (GPU)
  eval         evaluate one condition on one or more frozen v1 families (GPU)
  summarize    merge partial evals, paired stats, verdict, results JSON/MD
"""
from __future__ import annotations

import argparse
import bisect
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import general_semantics as gs  # noqa: E402

# ------------------------------------------------------------------ constants
CKPT = ROOT / "runs" / "abl_16k_fullkv_gelu_full" / "best.pt"
SLEEP_LORA = ROOT / "runs" / "abl_16k_fullkv_gelu_full" / "sleep_lora.pt"
TOK_PATH = ROOT / "corpus_v2" / "bpe_16k.json"
TRAIN_BIN = ROOT / "corpus_v2" / "v2_16k" / "train.bin"
VAL_BIN = ROOT / "corpus_v2" / "v2_16k" / "val.bin"
TASKS_PATH = ROOT / "general_semantics_tasks.jsonl"
TASKS_META_PATH = ROOT / "general_semantics_tasks.meta.json"
CORPUS_META = ROOT / "corpus_v2" / "meta.json"
ART = ROOT / "runs" / "metal_16k" / "meta_learning"
RESULTS_DIR = ROOT / "meta_learning_results"
OUT_JSON = ROOT / "meta_learning_pilot_results.json"
OUT_MD = ROOT / "meta_learning_pilot_results.md"
BOUNDARY_CACHE = ART / "train_boundaries.json"
TRAIN_CACHE = ART / "train_cache.pt"
EVAL_CACHE = ART / "eval_cache.pt"

SEED = 20261223
D_MODEL = 512
VOCAB = 16384
CTX = 256
K_SUPPORT = 32
MIN_PROMPT = 20
MAX_PROMPT = 180
MAX_ANSWER = 3
N_TRAIN_EP = 1400
N_VAL_EP = 140
N_HOLD_BOOKS = 20
BOUNDARY_MARGIN_TOKENS = 2000
INNER_K = 3
LR_INNER_GRID = (0.02, 0.05, 0.2, 1.0)
OUTER_LR = 3e-4
OUTER_BATCH = 16
OUTER_EPOCHS = 3
EVAL_CHUNK = 8

V1_BOOK_IDS = (24, 82, 121, 144, 62, 165)
V2_BOOK_IDS = (77, 222, 269, 166, 95, 326, 130, 168, 365, 1122, 383, 790)
SUITE_SHA_EXPECTED = "d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c"
V2_SHA_EXPECTED = "f90ccbeafe84a0bcf84dfb39ed7e2c2cf07adb7ff9491d4ba080e187fa1c9e25"

CONDITIONS = ("base", "meta", "static", "random_init", "shuffled_support",
              "wrong_support", "blank_support")
FAMILIES = ("cloze_open", "cloze_mc", "paraphrase")
# published base reference (general_semantics_baseline_results.json / README)
BASE_REFERENCE = {
    "cloze_open": {"n": 144, "correct": 4, "nll_per_token": 6.418},
    "cloze_mc": {"n": 144, "correct": 104},
    "paraphrase": {"n": 144, "correct": 0, "nll_per_token": 11.558},
}


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------- frozen suite
def load_v1_tasks():
    meta = json.loads(TASKS_META_PATH.read_text(encoding="utf-8"))
    sha = gs.sha256_file(TASKS_PATH)
    if sha != meta.get("tasks_sha256"):
        raise RuntimeError(f"frozen v1 tasks sha mismatch: {sha} != {meta.get('tasks_sha256')}")
    tasks = [json.loads(l) for l in TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    return tasks, meta, sha


def verify_frozen(meta):
    sha = gs.sha256_file(TASKS_PATH)
    if sha != meta.get("tasks_sha256") or sha != SUITE_SHA_EXPECTED:
        raise RuntimeError(f"frozen v1 tasks sha verification failed: {sha}")
    return sha


def sha_or_none(path):
    p = Path(path)
    return gs.sha256_file(p) if p.exists() else None


# ------------------------------------------------------- train-book boundaries
def build_boundaries_cmd(args):
    """Recompute per-train-book token boundaries in train.bin via bpe_16k (CPU)."""
    ART.mkdir(parents=True, exist_ok=True)
    meta = json.loads(CORPUS_META.read_text(encoding="utf-8"))
    chars = {b["id"]: int(b["chars"]) for b in meta["books"]}
    train_ids = [int(x) for x in meta["train_ids"]]
    train_txt = (ROOT / "corpus_v2" / "train.txt").read_text(encoding="utf-8")
    expect_chars = sum(chars[i] for i in train_ids) + 2 * (len(train_ids) - 1) + 1
    if abs(expect_chars - len(train_txt)) > 2:
        raise RuntimeError(f"train.txt length mismatch {len(train_txt)} vs {expect_chars}")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK_PATH))
    train_len = len(np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r"))
    t0 = time.time()
    boundaries = []
    c = 0
    tot = 0
    for k, bid in enumerate(train_ids):
        clen = chars[bid]
        seg = train_txt[c:c + clen]
        ntok = 0
        for i in range(0, len(seg), 500_000):
            ntok += len(tok.encode(seg[i:i + 500_000], add_special_tokens=False).ids)
        boundaries.append({"book_id": bid, "tok_start": int(tot), "tok_end": int(tot + ntok),
                           "chars": clen})
        tot += ntok
        c += clen + 2
        if (k + 1) % 40 == 0:
            print(f"[mlp-bound] {k+1}/{len(train_ids)} books, {tot} tokens ({time.time()-t0:.1f}s)", flush=True)
    drift = tot - train_len
    if abs(drift) > max(5000, int(0.001 * train_len)):
        raise RuntimeError(f"boundary token total drift too large: {tot} vs {train_len}")
    out = {"created_utc": now_utc(), "train_len": int(train_len), "recomputed_tokens": int(tot),
           "drift_tokens": int(drift), "n_books": len(boundaries), "boundaries": boundaries}
    BOUNDARY_CACHE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[mlp-bound] wrote {BOUNDARY_CACHE} books={len(boundaries)} tok={tot} drift={drift} "
          f"({time.time()-t0:.1f}s)", flush=True)
    return out


def load_boundaries():
    if not BOUNDARY_CACHE.exists():
        raise FileNotFoundError(f"missing {BOUNDARY_CACHE}; run `meta_learning_pilot.py boundaries` first")
    return json.loads(BOUNDARY_CACHE.read_text(encoding="utf-8"))


# ------------------------------------------------------------- episode mining
def target_span_at(tok, ids_arr, i: int):
    """(word, answer_ids) if token i starts a complete lowercase content word (same rules as suite)."""
    if i < 0 or i + 4 > len(ids_arr):
        return None
    dec = tok.decode([int(x) for x in ids_arr[i:i + 4]])
    m = re.match(r"^ ([a-z]{5,})(?![A-Za-z])", dec)
    if not m:
        return None
    word = m.group(1)
    if word in gs.STOP:
        return None
    aid = tok.encode(" " + word, add_special_tokens=False).ids
    if not (1 <= len(aid) <= MAX_ANSWER):
        return None
    if [int(x) for x in ids_arr[i:i + len(aid)]] != [int(x) for x in aid]:
        return None
    return word, [int(x) for x in aid]


def mine_episodes(tok, ids_arr, boundaries, n_items, allowed_books, seed, max_answer_tokens=1):
    """Mine natural cloze episodes from train.bin at positions inside allowed train books.

    Mirrors the frozen-suite target rules; samples only one-token answers for the meta
    objective and stays >= BOUNDARY_MARGIN_TOKENS away from recomputed book boundaries.
    """
    rng = random.Random(int(seed))
    starts = [b["tok_start"] for b in boundaries]
    n = len(ids_arr)
    items = []
    attempts = 0
    max_attempts = max(30000, int(n_items) * 400)
    lo_i = MAX_PROMPT + 40
    while len(items) < int(n_items) and attempts < max_attempts:
        attempts += 1
        i = rng.randrange(lo_i, n - 8)
        bi = bisect.bisect_right(starts, i) - 1
        if bi < 0 or bi >= len(boundaries):
            continue
        b = boundaries[bi]
        if not (b["tok_start"] + BOUNDARY_MARGIN_TOKENS <= i < b["tok_end"] - BOUNDARY_MARGIN_TOKENS):
            continue
        if int(b["book_id"]) not in allowed_books:
            continue
        got = target_span_at(tok, ids_arr, i)
        if got is None:
            continue
        word, aid = got
        if len(aid) > max_answer_tokens:
            continue
        u = rng.random()
        if u < 0.60:
            P = rng.randint(20, 40)
        elif u < 0.85:
            P = rng.randint(40, 70)
        else:
            P = rng.randint(70, MAX_PROMPT)
        p_start = i - P
        if p_start < 0 or p_start <= b["tok_start"]:
            continue
        pid = [int(x) for x in ids_arr[p_start:i]]
        if len(pid) < MIN_PROMPT or len(pid) > MAX_PROMPT:
            continue
        if set(aid) & set(pid):
            continue
        prompt_text = tok.decode(pid)
        if word in set(gs.words_lower(prompt_text)):
            continue
        if len(pid) + len(aid) > CTX - 3:
            continue
        items.append({"item_id": f"mlp:{len(items):05d}", "word": word,
                      "prompt_ids": pid, "answer_ids": aid, "pos": int(i),
                      "book_id": int(b["book_id"]), "prompt_tokens": len(pid),
                      "answer_tokens": len(aid)})
    return items, attempts


# --------------------------------------------------------------- leakage check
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


def leakage_check(items, corpus_meta, log=print):
    """Book-id disjointness + 16-token shingle overlap vs frozen v1/v2 books."""
    used = set(int(x) for x in corpus_meta["train_ids"]) | set(int(x) for x in corpus_meta["val_ids"]) | \
        set(int(x) for x in corpus_meta["stream_ids"])
    forbidden = set(V1_BOOK_IDS) | set(V2_BOOK_IDS)
    id_overlap = sorted(used & forbidden)
    shingles = set()
    book_files = {}
    for bid in V1_BOOK_IDS:
        book_files[bid] = ROOT / "data" / "general_semantics_books" / f"pg{bid}.ids.npy"
    for bid in V2_BOOK_IDS:
        book_files[bid] = ROOT / "data" / "general_semantics_books_v2" / f"pg{bid}.ids.npy"
    missing = []
    for bid, p in book_files.items():
        if not p.exists():
            missing.append(str(p))
            continue
        arr = np.load(p)
        shingles.update(window_hashes(arr, 16).tolist())
    total_windows = 0
    matched = 0
    shingle_arr = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))
    if len(shingle_arr):
        shingle_arr.sort()
    for it in items:
        seq = np.asarray(list(it["prompt_ids"]) + list(it["answer_ids"]), dtype=np.uint64)
        ws = window_hashes(seq, 16)
        total_windows += len(ws)
        if len(ws) and len(shingle_arr):
            pos = np.searchsorted(shingle_arr, ws)
            pos = np.clip(pos, 0, len(shingle_arr) - 1)
            matched += int((shingle_arr[pos] == ws).sum())
    rep = {
        "book_id_overlap_corpus_vs_v1_v2": id_overlap,
        "v1_v2_book_id_sets": {"v1": list(V1_BOOK_IDS), "v2": list(V2_BOOK_IDS)},
        "shingle_k": 16,
        "shingle_set_size": len(shingles),
        "episode_windows": int(total_windows),
        "episode_windows_matched": int(matched),
        "episode_match_rate": round(matched / max(total_windows, 1), 6),
        "missing_book_files": missing,
    }
    log(f"[mlp-leak] id_overlap={id_overlap} shingle_match={matched}/{total_windows} "
        f"({rep['episode_match_rate']}) missing={len(missing)}")
    if id_overlap:
        raise RuntimeError(f"forbidden book ids present in corpus_v2: {id_overlap}")
    return rep


# --------------------------------------------------------------- head helpers
def support_loss_batched(dA_b, b_b, H, mask, tgt, E):
    """Mean CE per episode of head predictor ((h(I+dA)+b)E^T) on support positions.

    H [B,K,d] float32, dA_b [B,d,d], b_b [B,d], mask [B,K] float, tgt [B,K] long (-100 pad),
    E [V,d] float32. Returns per-episode loss [B].
    """
    z = torch.einsum("bkd,bde->bke", H, dA_b) + H + b_b.unsqueeze(1)
    logits = z @ E.t()
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                         reduction="none", ignore_index=-100).reshape(tgt.shape)
    per = (ce * mask).sum(1) / mask.sum(1).clamp(min=1.0)
    return per


def inner_adapt(dA_init, b_init, H, mask, tgt, E, k=INNER_K, lr=0.05):
    """Per-episode k-step SGD inner adaptation, vectorized over the batch.

    Returns (dA_b [B,d,d], b_b [B,d]) leaf tensors with requires_grad=True.
    """
    B = H.shape[0]
    dA_b = dA_init.unsqueeze(0).expand(B, -1, -1).clone().detach().requires_grad_(True)
    b_b = b_init.unsqueeze(0).expand(B, -1).clone().detach().requires_grad_(True)
    for _ in range(int(k)):
        per = support_loss_batched(dA_b, b_b, H, mask, tgt, E)
        gA, gb = torch.autograd.grad(per.sum(), (dA_b, b_b))
        with torch.no_grad():
            dA_b = dA_b - float(lr) * gA
            b_b = b_b - float(lr) * gb
        dA_b = dA_b.detach().requires_grad_(True)
        b_b = b_b.detach().requires_grad_(True)
    return dA_b, b_b


def query_logits_batched(h_q, base_logits, dA_b, b_b, E):
    """base_logits + (h_q @ dA_b + b_b) @ E^T for matched per-row params."""
    z = torch.einsum("bd,bde->be", h_q, dA_b) + b_b
    return base_logits + z @ E.t()


class ReadoutHead(nn.Module):
    def __init__(self, d: int = D_MODEL, init: str = "zero", seed: int = 0):
        super().__init__()
        self.dA = nn.Parameter(torch.zeros(d, d))
        self.b = nn.Parameter(torch.zeros(d))
        if init == "random":
            g = torch.Generator().manual_seed(int(seed))
            with torch.no_grad():
                self.dA.copy_(torch.randn(d, d, generator=g) * 0.02)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# ------------------------------------------------------------- forward helpers
def forward_sequences(model, seqs, device, batch_size=32, want_all_h=False):
    """Forward unique id sequences; return per-seq h_last/logits_last (and full h optionally)."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = [None] * len(seqs)
    model.eval()
    with torch.inference_mode():
        for b0 in range(0, len(order), batch_size):
            idxs = order[b0:b0 + batch_size]
            lens = [len(seqs[i]) for i in idxs]
            T = max(lens)
            xb = torch.zeros((len(idxs), T), dtype=torch.long, device=device)
            for r, i in enumerate(idxs):
                if lens[r] > CTX:
                    raise ValueError(f"sequence length {lens[r]} > ctx {CTX}")
                xb[r, :lens[r]] = torch.as_tensor(seqs[i], dtype=torch.long, device=device)
            logits, _loss, h = model(xb)
            for r, i in enumerate(idxs):
                li = lens[r] - 1
                hl = h[r, li].float().cpu()
                ll = logits[r, li].float().cpu()
                if want_all_h:
                    out[i] = (h[r, :lens[r]].float().cpu(), hl, ll)
                else:
                    out[i] = (hl, ll)
    return out


def load_cortex(device):
    from cortex_v2 import OwnCortex
    cortex = OwnCortex(CKPT, device=device)
    for p in cortex.model.parameters():
        p.requires_grad_(False)
    cortex.model.eval()
    return cortex


# ------------------------------------------------------------- prepare (train)
def prepare_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    bdata = load_boundaries()
    boundaries = bdata["boundaries"]
    cmeta = json.loads(CORPUS_META.read_text(encoding="utf-8"))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK_PATH))
    train_mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    n_train_tok = len(train_mm)
    hold_books = sorted(random.Random(SEED).sample([int(x) for x in cmeta["train_ids"]], N_HOLD_BOOKS))
    hold_set = set(hold_books)
    train_books = set(int(x) for x in cmeta["train_ids"]) - hold_set
    print(f"[mlp-prep] holdout train books n={len(hold_books)} ids={hold_books}", flush=True)
    t0 = time.time()
    items_tr, att_tr = mine_episodes(tok, train_mm, boundaries, N_TRAIN_EP, train_books, SEED + 1)
    items_va, att_va = mine_episodes(tok, train_mm, boundaries, N_VAL_EP, hold_set, SEED + 2)
    for it in items_tr:
        it["split"] = "train"
    for it in items_va:
        it["split"] = "val"
    items = items_tr + items_va
    print(f"[mlp-prep] mined train={len(items_tr)} val={len(items_va)} "
          f"(attempts {att_tr}/{att_va}) in {time.time()-t0:.1f}s", flush=True)
    leak = leakage_check(items, cmeta)
    # train token frequencies (for eval frequency strata + provenance)
    freq = np.bincount(np.asarray(train_mm[:min(n_train_tok, 12_000_000)]).astype(np.int64),
                       minlength=VOCAB).astype(np.int64)
    # forward prompts for support hidden states + query hidden/base logits
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t1 = time.time()
    cortex = load_cortex(device)
    model = cortex.model
    E = model.tok_emb.weight.detach().float().cpu().clone()
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("expected tied embedding/head weights")
    seqs = [it["prompt_ids"] for it in items]
    fw = forward_sequences(model, seqs, device, batch_size=32, want_all_h=True)
    N = len(items)
    H_sup = torch.zeros((N, K_SUPPORT, D_MODEL), dtype=torch.float16)
    sup_mask = torch.zeros((N, K_SUPPORT), dtype=torch.float32)
    sup_tgt = torch.full((N, K_SUPPORT), -100, dtype=torch.long)
    h_q = torch.zeros((N, D_MODEL), dtype=torch.float16)
    base_logits = torch.zeros((N, VOCAB), dtype=torch.float32)
    y = torch.zeros((N,), dtype=torch.long)
    for i, it in enumerate(items):
        h_all, hl, ll = fw[i]
        pid = it["prompt_ids"]
        T = len(pid)
        L = min(K_SUPPORT, T - 1)
        H_sup[i, :L] = h_all[T - 1 - L:T - 1].half()
        sup_tgt[i, :L] = torch.as_tensor(pid[T - L:T], dtype=torch.long)
        sup_mask[i, :L] = 1.0
        h_q[i] = hl.half()
        base_logits[i] = ll
        y[i] = int(it["answer_ids"][0])
    # sanity: base logits == h_q @ E^T (post-LN tied head)
    with torch.no_grad():
        chk = base_logits[:32] - h_q[:32].float() @ E.t()
        max_diff = float(chk.abs().max())
    print(f"[mlp-prep] forward {N} episodes in {time.time()-t1:.1f}s; base-logit==hE^T maxdiff={max_diff:.2e}; "
          f"lora_loaded={cortex.lora_loaded}", flush=True)
    if max_diff > 5e-2:
        raise RuntimeError(f"base logits not equal to h @ E^T (maxdiff {max_diff})")
    payload = {
        "schema": "meta_learning_train_cache_v1",
        "created_utc": now_utc(),
        "seed": SEED,
        "k_support": K_SUPPORT,
        "hold_books": hold_books,
        "leakage": leak,
        "items": [{k: it[k] for k in ("item_id", "word", "pos", "book_id", "prompt_tokens",
                                      "answer_tokens", "split", "prompt_ids", "answer_ids")}
                  for it in items],
        "E": E,
        "H_sup": H_sup,
        "sup_mask": sup_mask,
        "sup_tgt": sup_tgt,
        "h_q": h_q,
        "base_logits": base_logits,
        "y": y,
        "token_freq": torch.from_numpy(freq),
        "provenance": {
            "checkpoint_sha256": sha_or_none(CKPT),
            "sleep_lora_sha256": sha_or_none(SLEEP_LORA),
            "sleep_lora_loaded": bool(cortex.lora_loaded),
            "tokenizer_sha256": gs.sha256_file(TOK_PATH),
            "train_bin_sha256": gs.sha256_file(TRAIN_BIN),
            "corpus_meta_sha256": gs.sha256_file(CORPUS_META),
            "boundaries_sha256": gs.sha256_file(BOUNDARY_CACHE),
            "frozen_tasks_sha256": verify_frozen(json.loads(TASKS_META_PATH.read_text(encoding="utf-8"))),
        },
    }
    torch.save(payload, TRAIN_CACHE)
    (ART / "train_items_meta.json").write_text(json.dumps(
        {"created_utc": now_utc(), "n_train": len(items_tr), "n_val": len(items_va),
         "hold_books": hold_books, "leakage": leak,
         "items": payload["items"]}, indent=1), encoding="utf-8")
    print(f"[mlp-prep] wrote {TRAIN_CACHE} ({TRAIN_CACHE.stat().st_size/1e6:.1f} MB) "
          f"elapsed={time.time()-t0:.1f}s", flush=True)
    return payload


# --------------------------------------------------------------- lr diagnostics
def probe_lr_cmd(args):
    """Train-only: measure support-NLL reduction per inner lr on internal-val episodes."""
    payload = torch.load(TRAIN_CACHE, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    E = payload["E"].float().to(device)
    val_idx = [i for i, it in enumerate(payload["items"]) if it["split"] == "val"]
    H = payload["H_sup"].float()
    mask = payload["sup_mask"].float()
    tgt = payload["sup_tgt"].long()
    res = {"created_utc": now_utc(), "n_val": len(val_idx), "k": INNER_K,
           "grid": list(LR_INNER_GRID), "probe": [], "selection_rule":
           "largest lr in grid whose mean 3-step support-NLL reduction (nats) lies in [0.05, 0.50]; "
           "else closest to that interval"}
    zero = torch.zeros(D_MODEL, D_MODEL, device=device)
    zb = torch.zeros(D_MODEL, device=device)
    for lr in LR_INNER_GRID:
        befores, afters, moves = [], [], []
        for b0 in range(0, len(val_idx), 16):
            idx = val_idx[b0:b0 + 16]
            Hb = H[idx].to(device)
            mb = mask[idx].to(device)
            tb = tgt[idx].to(device)
            with torch.enable_grad():
                bef = support_loss_batched(zero.unsqueeze(0).expand(len(idx), -1, -1),
                                           zb.unsqueeze(0).expand(len(idx), -1),
                                           Hb, mb, tb, E)
                dA_b, b_b = inner_adapt(zero, zb, Hb, mb, tb, E, k=INNER_K, lr=lr)
                aft = support_loss_batched(dA_b, b_b, Hb, mb, tb, E)
            befores.extend(bef.detach().cpu().tolist())
            afters.extend(aft.detach().cpu().tolist())
            moves.extend((dA_b.detach().flatten(1).norm(dim=1) / math.sqrt(D_MODEL * D_MODEL)).cpu().tolist())
        red = float(np.mean(befores) - np.mean(afters))
        rec = {"lr": lr, "support_nll_before": round(float(np.mean(befores)), 4),
               "support_nll_after": round(float(np.mean(afters)), 4),
               "support_nll_reduction": round(red, 4),
               "rms_dA_move": round(float(np.mean(moves)), 6)}
        res["probe"].append(rec)
        print(f"[mlp-lr] lr={lr} support nll {rec['support_nll_before']} -> "
              f"{rec['support_nll_after']} (red {red:.4f}) rms_move={rec['rms_dA_move']}", flush=True)
    good = [r for r in res["probe"] if 0.05 <= r["support_nll_reduction"] <= 0.50]
    if good:
        sel = max(good, key=lambda r: r["lr"])
    else:
        def dist(r):
            x = r["support_nll_reduction"]
            return 0.0 if 0.05 <= x <= 0.50 else (0.05 - x if x < 0.05 else x - 0.50)
        sel = min(res["probe"], key=dist)
    res["selected_lr_inner"] = sel["lr"]
    res["selected_record"] = sel
    (ART / "lr_selection.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[mlp-lr] selected lr_inner={sel['lr']} -> {ART / 'lr_selection.json'}", flush=True)
    return res


def get_lr_inner():
    p = ART / "lr_selection.json"
    if p.exists():
        return float(json.loads(p.read_text(encoding="utf-8"))["selected_lr_inner"])
    return 0.05


# --------------------------------------------------------------------- train
def _batch_tensors(payload, idx, device):
    idx_t = torch.as_tensor(idx, dtype=torch.long)
    H = payload["H_sup"][idx_t].float().to(device)
    mask = payload["sup_mask"][idx_t].float().to(device)
    tgt = payload["sup_tgt"][idx_t].long().to(device)
    hq = payload["h_q"][idx_t].float().to(device)
    base = payload["base_logits"][idx_t].float().to(device)
    y = payload["y"][idx_t].long().to(device)
    return H, mask, tgt, hq, base, y


def _eval_episode_split(head, payload, idx, E, device, lr_inner, k=INNER_K, mode="meta"):
    """Return (mean query NLL, top-1 acc) on given train episodes (no outer update)."""
    nlls, correct = [], []
    with torch.enable_grad():
        for b0 in range(0, len(idx), 32):
            bidx = idx[b0:b0 + 32]
            H, mask, tgt, hq, base, y = _batch_tensors(payload, bidx, device)
            if mode == "meta":
                dA_b, b_b = inner_adapt(head.dA, head.b, H, mask, tgt, E, k=k, lr=lr_inner)
                logits = query_logits_batched(hq, base, dA_b, b_b, E)
            else:
                logits = base + (hq @ head.dA + head.b) @ E.t()
            with torch.no_grad():
                nll = F.cross_entropy(logits, y, reduction="none")
                pred = logits.argmax(-1)
                nlls.extend(nll.cpu().tolist())
                correct.extend((pred == y).float().cpu().tolist())
    return float(np.mean(nlls)), float(np.mean(correct))


def train_cmd(args):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    mode = args.mode
    lr_inner = float(args.lr_inner) if args.lr_inner else get_lr_inner()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(TRAIN_CACHE, map_location="cpu")
    E = payload["E"].float().to(device)
    items = payload["items"]
    train_idx = [i for i, it in enumerate(items) if it["split"] == "train"]
    val_idx = [i for i, it in enumerate(items) if it["split"] == "val"]
    ckpt_path = ART / f"{mode}_head.pt"
    log_path = RESULTS_DIR / f"train_{mode}.json"
    head = ReadoutHead().to(device)
    opt = torch.optim.Adam(head.parameters(), lr=float(args.outer_lr))
    state = {"epoch": 0, "pos": 0, "step": 0, "history": [], "lr_inner": lr_inner,
             "mode": mode, "outer_lr": float(args.outer_lr), "epochs": OUTER_EPOCHS,
             "batch": OUTER_BATCH, "inner_k": INNER_K}
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu")
        head.load_state_dict(ck["head"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"[mlp-train] resumed {mode} epoch={state['epoch']} pos={state['pos']} step={state['step']}", flush=True)
    t0 = time.time()
    print(f"[mlp-train] mode={mode} lr_inner={lr_inner} outer_lr={args.outer_lr} batch={OUTER_BATCH} "
          f"train_ep={len(train_idx)} val_ep={len(val_idx)} max_seconds={args.max_seconds}", flush=True)
    zero_head = ReadoutHead().to(device)
    b_tr_nll, b_tr_acc = _eval_episode_split(zero_head, payload, train_idx, E, device, lr_inner, mode="static")
    b_va_nll, b_va_acc = _eval_episode_split(zero_head, payload, val_idx, E, device, lr_inner, mode="static")
    print(f"[mlp-train] BASE (dA=0,b=0) query train_nll={b_tr_nll:.4f} top1={b_tr_acc:.3f} | "
          f"val_nll={b_va_nll:.4f} top1={b_va_acc:.3f}", flush=True)
    state["base_train_nll"] = round(b_tr_nll, 4)
    state["base_val_nll"] = round(b_va_nll, 4)
    state["base_val_top1"] = round(b_va_acc, 4)
    stop = False
    while state["epoch"] < OUTER_EPOCHS and not stop:
        ep = state["epoch"]
        order = list(train_idx)
        random.Random(SEED + 1000 * ep).shuffle(order)
        pos = state["pos"]
        while pos + OUTER_BATCH <= len(order):
            if time.time() - t0 >= args.max_seconds:
                stop = True
                break
            idx = order[pos:pos + OUTER_BATCH]
            H, mask, tgt, hq, base, y = _batch_tensors(payload, idx, device)
            if mode == "meta":
                dA_adapt, b_adapt = inner_adapt(head.dA, head.b, H, mask, tgt, E, k=INNER_K, lr=lr_inner)
                logits_q = query_logits_batched(hq, base, dA_adapt, b_adapt, E)
                per = F.cross_entropy(logits_q, y, reduction="none")
                loss = per.sum()
                gA, gb = torch.autograd.grad(loss, (dA_adapt, b_adapt))
                head.zero_grad()
                head.dA.grad = gA.mean(0)
                head.b.grad = gb.mean(0)
                opt.step()
            else:
                logits_q = base + (hq @ head.dA + head.b) @ E.t()
                loss = F.cross_entropy(logits_q, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            pos += OUTER_BATCH
            state["step"] += 1
            state["pos"] = pos
            if state["step"] % args.log_every == 0:
                with torch.no_grad():
                    tr_nll = float(loss.detach().cpu() / max(len(idx), 1))
                    acc = float((logits_q.argmax(-1) == y).float().mean().cpu())
                rec = {"step": state["step"], "epoch": ep, "train_nll": round(tr_nll, 4),
                       "train_top1": round(acc, 4), "elapsed_s": round(time.time() - t0, 1),
                       "dA_norm": round(float(head.dA.detach().norm().cpu()), 4)}
                state["history"].append(rec)
                print(f"[mlp-train] {mode} step={state['step']} ep={ep} loss={tr_nll:.4f} acc={acc:.3f} "
                      f"dA_norm={rec['dA_norm']} ({rec['elapsed_s']}s)", flush=True)
            if state["step"] % args.val_every == 0:
                vn, va = _eval_episode_split(head, payload, val_idx, E, device, lr_inner, mode=mode)
                rec = {"step": state["step"], "epoch": ep, "val_nll": round(vn, 4),
                       "val_top1": round(va, 4), "elapsed_s": round(time.time() - t0, 1)}
                state["history"].append(rec)
                print(f"[mlp-train] {mode} step={state['step']} VAL nll={vn:.4f} top1={va:.3f} "
                      f"({rec['elapsed_s']}s)", flush=True)
            if state["step"] % 10 == 0:
                torch.save({"mode": mode, "head": head.state_dict(),
                            "opt": opt.state_dict(), "state": state}, ckpt_path)
        if not stop:
            state["epoch"] = ep + 1
            state["pos"] = 0
        torch.save({"mode": mode, "head": head.state_dict(),
                    "opt": opt.state_dict(), "state": state}, ckpt_path)
    vn, va = _eval_episode_split(head, payload, val_idx, E, device, lr_inner, mode=mode)
    state["final_val_nll"] = round(vn, 4)
    state["final_val_top1"] = round(va, 4)
    state["finished"] = state["epoch"] >= OUTER_EPOCHS
    torch.save({"mode": mode, "head": head.state_dict(), "opt": opt.state_dict(), "state": state},
               ckpt_path)
    prov = {"created_utc": now_utc(), "mode": mode, "lr_inner": lr_inner,
            "outer_lr": float(args.outer_lr), "batch": OUTER_BATCH, "inner_k": INNER_K,
            "epochs": OUTER_EPOCHS, "n_params": head.n_params(),
            "base_train_nll": state.get("base_train_nll"),
            "base_val_nll": state.get("base_val_nll"),
            "base_val_top1": state.get("base_val_top1"),
            "final_val_nll": vn, "final_val_top1": va,
            "finished": state["finished"], "elapsed_seconds": round(time.time() - t0, 1),
            "history": state["history"],
            "head_sha256": gs.sha256_file(ckpt_path),
            "train_cache_provenance": payload.get("provenance", {})}
    log_path.write_text(json.dumps(prov, indent=1), encoding="utf-8")
    print(f"[mlp-train] wrote {ckpt_path} val_nll={vn:.4f} val_top1={va:.3f} "
          f"finished={state['finished']} elapsed={prov['elapsed_seconds']}s", flush=True)
    return prov


# ---------------------------------------------------------------- eval cache
def cache_eval_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tasks, tmeta, sha_tasks = load_v1_tasks()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # collect unique sequences
    seq_map = {}
    prompt_keys = set()
    fam_items = {}
    for fam in FAMILIES:
        items = []
        for t in [x for x in tasks if x["family"] == fam]:
            pid = [int(x) for x in gs.encode(t["prompt"])]
            pk = tuple(pid)
            seq_map[pk] = None
            prompt_keys.add(pk)
            if fam in ("cloze_open", "paraphrase"):
                aid = [int(x) for x in gs.encode(t["answer"])]
                ks = []
                for j in range(len(aid)):
                    k = tuple(pid + aid[:j])
                    seq_map[k] = None
                    ks.append(k)
                items.append({"id": t["id"], "book": t["book"], "item_id": t["item_id"],
                              "answer_text": t.get("answer_text"), "answer_ids": aid,
                              "n_tokens": len(aid), "prompt_key": pk, "ans_keys": ks,
                              "variant": t.get("variant")})
            else:
                cids = [[int(x) for x in gs.encode(c)] for c in t["candidates"]]
                cks = []
                for cid in cids:
                    ks = []
                    for j in range(len(cid)):
                        k = tuple(pid + cid[:j])
                        seq_map[k] = None
                        ks.append(k)
                    cks.append(ks)
                items.append({"id": t["id"], "book": t["book"], "item_id": t["item_id"],
                              "answer": int(t["answer"]), "answer_text": t.get("answer_text"),
                              "candidates": t["candidates"], "cand_ids": cids,
                              "prompt_key": pk, "cand_keys": cks,
                              "n_tokens": len(cids[int(t["answer"])])})
        fam_items[fam] = items
    keys = list(seq_map.keys())
    print(f"[mlp-eval] unique sequences={len(keys)} (prompts={len(prompt_keys)})", flush=True)
    t0 = time.time()
    seq_keys = [list(k) for k in keys]
    cortex = load_cortex(device)
    model = cortex.model
    E = model.tok_emb.weight.detach().float().cpu().clone()
    fw = forward_sequences(model, seq_keys, device, batch_size=32, want_all_h=True)
    print(f"[mlp-eval] forward done in {time.time()-t0:.1f}s lora_loaded={cortex.lora_loaded}", flush=True)
    seq_index = {}
    seqs = []
    for i, k in enumerate(keys):
        h_all, hl, ll = fw[i]
        rec = {"key": list(k), "len": len(k), "h_last": hl.half(), "logits_last": ll}
        if k in prompt_keys:
            T = len(k)
            L = min(K_SUPPORT, T - 1)
            Hs = torch.zeros((K_SUPPORT, D_MODEL), dtype=torch.float16)
            tg = torch.full((K_SUPPORT,), -100, dtype=torch.long)
            mk = torch.zeros((K_SUPPORT,), dtype=torch.float32)
            Hs[:L] = h_all[T - 1 - L:T - 1].half()
            tg[:L] = torch.as_tensor(k[T - L:T], dtype=torch.long)
            mk[:L] = 1.0
            rec.update({"H_sup": Hs, "sup_mask": mk, "sup_tgt": tg})
        seqs.append(rec)
        seq_index[k] = i
    for fam, items in fam_items.items():
        for it in items:
            it["prompt_seq"] = seq_index[it.pop("prompt_key")]
            if fam in ("cloze_open", "paraphrase"):
                it["ans_seqs"] = [seq_index[k] for k in it.pop("ans_keys")]
            else:
                it["cand_seqs"] = [[seq_index[k] for k in ks] for ks in it.pop("cand_keys")]
    # token frequencies from train.bin sample (12M tokens, same as prepare) and full val guard marker
    train_mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    freq = np.bincount(np.asarray(train_mm[:12_000_000]).astype(np.int64), minlength=VOCAB)
    cache = {"schema": "meta_learning_eval_cache_v1", "created_utc": now_utc(),
             "E": E, "seqs": seqs, "families": fam_items,
             "token_freq": torch.from_numpy(freq.astype(np.int64)),
             "provenance": {
                 "frozen_tasks_sha256": sha_tasks,
                 "frozen_tasks_meta_sha256": gs.sha256_file(TASKS_META_PATH),
                 "checkpoint_sha256": sha_or_none(CKPT),
                 "sleep_lora_sha256": sha_or_none(SLEEP_LORA),
                 "sleep_lora_loaded": bool(cortex.lora_loaded),
                 "tokenizer_sha256": gs.sha256_file(TOK_PATH),
                 "val_bin_sha256": gs.sha256_file(VAL_BIN),
                 "val_bin_unchanged_retention_delta_nll": 0.0}}
    torch.save(cache, EVAL_CACHE)
    print(f"[mlp-eval] wrote {EVAL_CACHE} ({EVAL_CACHE.stat().st_size/1e6:.1f} MB) "
          f"elapsed={time.time()-t0:.1f}s", flush=True)
    # base rows from cache
    base_rows = {}
    for fam in FAMILIES:
        base_rows[fam] = score_family(cache, fam, None, cache["E"].to(device), device)
        s = summarize_family_rows(base_rows[fam], fam)
        print(f"[mlp-eval] BASE {fam}: n={s['n']} acc={s['acc']} nll/tok={s['mean_nll_per_token']}", flush=True)
        ref = BASE_REFERENCE.get(fam)
        if ref:
            print(f"[mlp-eval] reference {fam}: {ref}", flush=True)
    write_partial("base", "all", fam_rows=base_rows, cache=cache)


def write_partial(condition, tag, fam_rows, cache, extra=None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = cache.get("provenance", {}) if cache else {}
    payload = {"schema": "meta_learning_eval_v1", "created_utc": now_utc(),
               "condition": condition, "tag": tag, "families": fam_rows,
               "frozen_tasks_sha256": gs.sha256_file(TASKS_PATH),
               "frozen_tasks_ok": gs.sha256_file(TASKS_PATH) == SUITE_SHA_EXPECTED,
               "provenance": meta}
    if extra:
        payload.update(extra)
    path = RESULTS_DIR / f"eval_{condition}__{tag}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[mlp-eval] wrote {path}", flush=True)
    return path


# --------------------------------------------------------------------- scoring
def score_family(cache, fam, params_for_tasks, E, device, chunk=EVAL_CHUNK):
    """Score family rows. params_for_tasks(tasks_chunk) -> (dA [B,d,d], b [B,d]) or None for base."""
    items = cache["families"][fam]
    rows = []
    for b0 in range(0, len(items), chunk):
        batch = items[b0:b0 + chunk]
        dA_b = b_b = None
        if params_for_tasks is not None:
            dA_b, b_b = params_for_tasks(batch)
        rows.extend(_score_batch_direct(cache, fam, batch, dA_b, b_b, E, device))
    return rows


# --------------------------------------------------------- support/adapt logic
def _support_tensors(cache, batch):
    seqs = cache["seqs"]
    H = torch.stack([seqs[it["prompt_seq"]]["H_sup"] for it in batch]).float()
    mask = torch.stack([seqs[it["prompt_seq"]]["sup_mask"] for it in batch]).float()
    tgt = torch.stack([seqs[it["prompt_seq"]]["sup_tgt"] for it in batch]).long()
    return H, mask, tgt


def _all_supports(cache, fam):
    items = cache["families"][fam]
    seqs = cache["seqs"]
    H = torch.stack([seqs[it["prompt_seq"]]["H_sup"] for it in items]).float()
    mask = torch.stack([seqs[it["prompt_seq"]]["sup_mask"] for it in items]).float()
    tgt = torch.stack([seqs[it["prompt_seq"]]["sup_tgt"] for it in items]).long()
    return H, mask, tgt


def eval_condition_cmd(args):
    cond = args.condition
    if cond not in CONDITIONS:
        raise ValueError(f"unknown condition {cond}")
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    cache = torch.load(EVAL_CACHE, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    E = cache["E"].float().to(device)
    lr_inner = float(args.lr_inner) if args.lr_inner else get_lr_inner()
    head = None
    if cond in ("meta", "blank_support", "shuffled_support", "wrong_support"):
        ck = torch.load(ART / "meta_head.pt", map_location="cpu")
        head = ReadoutHead().to(device)
        head.load_state_dict(ck["head"])
    elif cond == "static":
        ck = torch.load(ART / "static_head.pt", map_location="cpu")
        head = ReadoutHead().to(device)
        head.load_state_dict(ck["head"])
    elif cond == "random_init":
        head = ReadoutHead(init="random", seed=SEED).to(device)
    print(f"[mlp-eval] condition={cond} families={families} lr_inner={lr_inner} "
          f"head={head is not None}", flush=True)
    fam_rows = {}
    t0 = time.time()
    for fam in families:
        items = cache["families"][fam]
        n = len(items)
        if cond == "base":
            params_fn = None
        elif cond in ("static", "blank_support"):
            dA_const = head.dA.detach().to(device)
            b_const = head.b.detach().to(device)

            def params_fn(batch, dA_const=dA_const, b_const=b_const):
                B = len(batch)
                return dA_const.unsqueeze(0).expand(B, -1, -1), b_const.unsqueeze(0).expand(B, -1)
        elif cond in ("meta", "random_init", "shuffled_support", "wrong_support"):
            H_all, mask_all, tgt_all = _all_supports(cache, fam)
            if cond == "shuffled_support":
                rng = random.Random(SEED + 17)
                for i in range(n):
                    L = int(mask_all[i].sum())
                    if L > 1:
                        perm = list(range(L))
                        rng.shuffle(perm)
                        tgt_all[i, :L] = tgt_all[i, :L][perm]
            if cond == "wrong_support":
                books = [it["book"] for it in items]
                map_other = []
                for i in range(n):
                    j = (i + 1) % n
                    while books[j] == books[i]:
                        j = (j + 1) % n
                    map_other.append(j)
                idx_t = torch.as_tensor(map_other, dtype=torch.long)
                H_all = H_all[idx_t]
                mask_all = mask_all[idx_t]
                tgt_all = tgt_all[idx_t]
            # chunked inner adaptation + query scoring below
        if cond in ("meta", "random_init", "shuffled_support", "wrong_support"):
            rows = []
            for b0 in range(0, n, EVAL_CHUNK):
                batch = items[b0:b0 + EVAL_CHUNK]
                Hb = H_all[b0:b0 + len(batch)].to(device)
                mb = mask_all[b0:b0 + len(batch)].to(device)
                tb = tgt_all[b0:b0 + len(batch)].to(device)
                with torch.enable_grad():
                    dA_b, b_b = inner_adapt(head.dA, head.b, Hb, mb, tb, E, k=INNER_K, lr=lr_inner)
                rows.extend(_score_batch_direct(cache, fam, batch, dA_b.detach(), b_b.detach(), E, device))
            fam_rows[fam] = rows
        else:
            fam_rows[fam] = score_family(cache, fam, params_fn, E, device)
        s = summarize_family_rows(fam_rows[fam], fam)
        print(f"[mlp-eval] {cond} {fam}: n={s['n']} acc={s['acc']} nll/tok={s['mean_nll_per_token']} "
              f"({time.time()-t0:.1f}s)", flush=True)
    tag = args.tag or "all"
    head_path = ART / f"{cond}_head.pt" if cond in ("meta", "static") else None
    write_partial(cond, tag, fam_rows=fam_rows, cache=cache,
                  extra={"lr_inner": lr_inner, "elapsed_seconds": round(time.time() - t0, 1),
                         "head_path": str(head_path.relative_to(ROOT)) if head_path else None,
                         "head_sha256": sha_or_none(head_path) if head_path else None})


def _score_batch_direct(cache, fam, batch, dA_b, b_b, E, device):
    """Score one chunk with per-task adapted params (mirrors score_family)."""
    seqs = cache["seqs"]
    B = len(batch)
    rows = []
    if fam in ("cloze_open", "paraphrase"):
        recs = []
        for i, it in enumerate(batch):
            for j, sidx in enumerate(it["ans_seqs"]):
                recs.append((i, j, sidx, int(it["answer_ids"][j])))
        h = torch.stack([seqs[r[2]]["h_last"] for r in recs]).to(device).float()
        base = torch.stack([seqs[r[2]]["logits_last"] for r in recs]).to(device).float()
        if dA_b is not None:
            ti = torch.as_tensor([r[0] for r in recs], dtype=torch.long, device=device)
            z = torch.einsum("md,mde->me", h, dA_b.to(device)[ti]) + b_b.to(device)[ti]
            logits = base + z @ E.t()
        else:
            logits = base
        logp = torch.log_softmax(logits, -1).cpu()
        argm = logp.argmax(-1)
        by_item = {}
        for m_i, (i, j, sidx, tgt_id) in enumerate(recs):
            by_item.setdefault(i, []).append((j, m_i, tgt_id))
        for i, it in enumerate(batch):
            entries = sorted(by_item[i], key=lambda x: x[0])
            preds = [int(argm[m_i]) for (_, m_i, _) in entries]
            nll = sum(float(-logp[m_i, tid]) for (_, m_i, tid) in entries)
            aid = it["answer_ids"]
            rows.append({
                "id": it["id"], "book": it["book"], "item_id": it["item_id"],
                "correct": int(all(p == a for p, a in zip(preds, aid))),
                "first_token_top1": int(bool(preds) and preds[0] == aid[0]),
                "nll": nll, "n_tokens": len(aid), "nll_per_token": nll / max(len(aid), 1),
                "pred_id": int(preds[0]) if preds else None, "gold": it.get("answer_text"),
                **({"variant": it.get("variant")} if fam == "paraphrase" else {}),
            })
    else:
        recs = []
        for i, it in enumerate(batch):
            for k, ks in enumerate(it["cand_seqs"]):
                for j, sidx in enumerate(ks):
                    recs.append((i, k, j, sidx, int(it["cand_ids"][k][j])))
        h = torch.stack([seqs[r[3]]["h_last"] for r in recs]).to(device).float()
        base = torch.stack([seqs[r[3]]["logits_last"] for r in recs]).to(device).float()
        if dA_b is not None:
            ti = torch.as_tensor([r[0] for r in recs], dtype=torch.long, device=device)
            z = torch.einsum("md,mde->me", h, dA_b.to(device)[ti]) + b_b.to(device)[ti]
            logits = base + z @ E.t()
        else:
            logits = base
        logp = torch.log_softmax(logits, -1).cpu()
        by_item = {}
        for m_i, (i, k, j, sidx, tgt_id) in enumerate(recs):
            by_item.setdefault(i, {}).setdefault(k, []).append((j, m_i, tgt_id))
        for i, it in enumerate(batch):
            cand_nll = []
            for k in range(len(it["cand_seqs"])):
                entries = sorted(by_item[i][k], key=lambda x: x[0])
                tot = sum(float(-logp[m_i, tid]) for (_, m_i, tid) in entries)
                cand_nll.append(tot / max(len(entries), 1))
            best = int(np.argmin(cand_nll))
            ans = int(it["answer"])
            rows.append({
                "id": it["id"], "book": it["book"], "item_id": it["item_id"],
                "correct": int(best == ans), "nll": cand_nll[ans],
                "n_tokens": len(it["cand_ids"][ans]), "nll_per_token": cand_nll[ans],
                "pred_id": best, "pred": it["candidates"][best].strip(),
                "gold": it["candidates"][ans].strip(),
                "choice_nll_per_token": [round(x, 5) for x in cand_nll],
            })
    return rows


# --------------------------------------------------------------------- stats
def summarize_family_rows(rows, fam):
    n = len(rows)
    k = sum(int(r["correct"]) for r in rows)
    acc = k / max(n, 1)
    nll = float(np.mean([r["nll_per_token"] for r in rows])) if rows else 0.0
    out = {"n": n, "correct": int(k), "acc": round(acc, 4), "wilson": gs.wilson(k, n),
           "mean_nll_per_token": round(nll, 4)}
    if fam in ("cloze_open", "paraphrase"):
        ft = sum(int(r.get("first_token_top1") or 0) for r in rows)
        out["first_token_top1"] = int(ft)
        out["first_token_acc"] = round(ft / max(n, 1), 4)
    return out


def book_boot_paired(rows_a, rows_b, field="correct", n_boot=2000, seed=1234):
    """Book-cluster bootstrap CI for mean(rows_a[field] - rows_b[field]) and acc diff."""
    b_by_id = {r["id"]: r for r in rows_b}
    books = sorted({r["book"] for r in rows_a})
    by_book = {b: [] for b in books}
    for r in rows_a:
        br = b_by_id.get(r["id"])
        if br is None:
            continue
        by_book[r["book"]].append((r, br))
    rng = random.Random(seed)
    diffs = []
    for _ in range(int(n_boot)):
        sample = [rng.choice(books) for _ in books]
        vals = []
        for b in sample:
            for ra, rb in by_book.get(b, []):
                if ra.get(field) is None or rb.get(field) is None:
                    continue
                vals.append(float(ra[field]) - float(rb[field]))
        if vals:
            diffs.append(float(np.mean(vals)))
    if not diffs:
        return None
    return {"mean_diff": round(float(np.mean(diffs)), 5),
            "ci": [round(float(np.quantile(diffs, 0.025)), 5),
                   round(float(np.quantile(diffs, 0.975)), 5)]}


def mcnemar_rows(rows_a, rows_b):
    b_by_id = {r["id"]: r for r in rows_b}
    b = c = 0
    for r in rows_a:
        br = b_by_id.get(r["id"])
        if br is None:
            continue
        ca, cb = int(r["correct"]), int(br["correct"])
        if ca == 1 and cb == 0:
            b += 1
        elif ca == 0 and cb == 1:
            c += 1
    n = b + c
    return {"b_up": b, "c_down": c, "mcnemar_p": round(gs.mcnemar_exact(b, c), 4) if n else 1.0}


def compare_family(rows_a, rows_b, fam):
    out = {
        "acc_diff": book_boot_paired(rows_a, rows_b, "correct"),
        "nll_diff": book_boot_paired(rows_a, rows_b, "nll_per_token"),
        "mcnemar": mcnemar_rows(rows_a, rows_b),
    }
    if fam in ("cloze_open", "paraphrase"):
        out["first_token_diff"] = book_boot_paired(rows_a, rows_b, "first_token_top1")
    return out


def strata_open(rows, base_rows, token_freq):
    by_id = {r["id"]: r for r in base_rows}
    out = {}
    # answer-length strata
    len_groups = {"1": [], "2-3": []}
    for r in rows:
        key = "1" if int(r["n_tokens"]) == 1 else "2-3"
        len_groups[key].append(r)
    out["answer_length"] = {}
    for k, rs in len_groups.items():
        if not rs:
            continue
        out["answer_length"][k] = {
            "n": len(rs), "acc": round(float(np.mean([r["correct"] for r in rs])), 4),
            "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rs])), 4),
            "base_acc": round(float(np.mean([by_id[r["id"]]["correct"] for r in rs if r["id"] in by_id] or [0])), 4),
            "base_nll": round(float(np.mean([by_id[r["id"]]["nll_per_token"] for r in rs if r["id"] in by_id] or [0])), 4),
        }
    # train-frequency quartile of gold first token
    freqs = []
    for r in rows:
        rows_id = r.get("id")
        # gold token id is not stored in rows; use first token of gold text via tokenizer at summarize
        freqs.append(r.get("_gold_freq", 0))
    if all("_gold_freq" in r for r in rows):
        vals = np.asarray([r["_gold_freq"] for r in rows], dtype=float)
        qs = np.quantile(vals, [0.25, 0.5, 0.75])
        out["freq_quartile"] = {}
        for qi, label in enumerate(["Q1", "Q2", "Q3", "Q4"]):
            if qi == 0:
                rs = [r for r in rows if r["_gold_freq"] <= qs[0]]
            elif qi == 1:
                rs = [r for r in rows if qs[0] < r["_gold_freq"] <= qs[1]]
            elif qi == 2:
                rs = [r for r in rows if qs[1] < r["_gold_freq"] <= qs[2]]
            else:
                rs = [r for r in rows if r["_gold_freq"] > qs[2]]
            if not rs:
                continue
            out["freq_quartile"][label] = {
                "n": len(rs),
                "acc": round(float(np.mean([r["correct"] for r in rs])), 4),
                "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rs])), 4),
                "base_acc": round(float(np.mean([by_id[r["id"]]["correct"] for r in rs if r["id"] in by_id] or [0])), 4),
            }
    return out


def summarize_cmd(args):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tasks, tmeta, sha_tasks = load_v1_tasks()
    verify_frozen(tmeta)
    # merge partials by condition
    conds = {}
    provenance = {}
    for p in sorted(RESULTS_DIR.glob("eval_*__*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        cond = d["condition"]
        if not d.get("frozen_tasks_ok", False):
            raise RuntimeError(f"partial {p} has bad frozen tasks sha")
        fams = conds.setdefault(cond, {})
        for fam, rows in d.get("families", {}).items():
            existing = {r["id"]: r for r in fams.get(fam, [])}
            for r in rows:
                existing[r["id"]] = r
            fams[fam] = list(existing.values())
        provenance[cond] = d.get("provenance", {})
    cache = torch.load(EVAL_CACHE, map_location="cpu")
    token_freq = cache["token_freq"].numpy() if "token_freq" in cache else None
    # provenance audit: frozen tasks / checkpoint / sleep LoRA / train-only metadata
    cur_ckpt = sha_or_none(CKPT)
    cur_lora = sha_or_none(SLEEP_LORA)
    prov_ckpts = {p.get("checkpoint_sha256") for p in provenance.values() if p}
    prov_loras = {p.get("sleep_lora_sha256") for p in provenance.values() if p}
    checkpoint_unchanged = bool(prov_ckpts) and prov_ckpts == {cur_ckpt}
    sleep_lora_unchanged = bool(prov_loras) and prov_loras == {cur_lora}
    train_meta = {}
    for m in ("meta", "static"):
        p = RESULTS_DIR / f"train_{m}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            train_meta[m] = {k: d.get(k) for k in (
                "mode", "lr_inner", "outer_lr", "batch", "inner_k", "epochs", "n_params",
                "final_val_nll", "final_val_top1", "finished", "elapsed_seconds", "head_sha256",
                "base_train_nll", "base_val_nll", "base_val_top1")}
    lr_sel = json.loads((ART / "lr_selection.json").read_text(encoding="utf-8")) \
        if (ART / "lr_selection.json").exists() else {}
    tim_path = ART / "train_items_meta.json"
    train_items = json.loads(tim_path.read_text(encoding="utf-8")) if tim_path.exists() else {}
    leak = train_items.get("leakage", {})
    bnd = json.loads(BOUNDARY_CACHE.read_text(encoding="utf-8")) if BOUNDARY_CACHE.exists() else {}
    # attach gold freq to open rows using tokenizer
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK_PATH))
    if "cloze_open" in conds.get("base", {}):
        for cond in conds:
            for r in conds[cond].get("cloze_open", []):
                ans_text = r.get("gold") or ""
                ids = tok.encode(" " + ans_text.strip(), add_special_tokens=False).ids if ans_text else []
                r["_gold_freq"] = int(token_freq[ids[0]]) if (ids and token_freq is not None) else 0
    base_rows = conds.get("base", {})
    fam_summary = {}
    comparisons = {}
    for fam in FAMILIES:
        if fam not in base_rows:
            continue
        fam_summary[fam] = {}
        comparisons[fam] = {}
        for cond, fams in conds.items():
            if fam not in fams:
                continue
            rows = fams[fam]
            s = summarize_family_rows(rows, fam)
            if cond != "base":
                cmp = compare_family(rows, base_rows[fam], fam)
                s["vs_base"] = cmp
                comparisons[fam][cond] = cmp
                if fam == "cloze_open":
                    s["strata"] = strata_open(rows, base_rows[fam], token_freq)
                    s["mde_vs_base_pp"] = gs.mde_pp(
                        summarize_family_rows(base_rows[fam], fam)["acc"], len(rows))
            fam_summary[fam][cond] = s
    # mechanism vs controls (content specificity)
    content_checks = {}
    if "meta" in conds:
        for fam in FAMILIES:
            if fam not in conds.get("meta", {}):
                continue
            mrows = conds["meta"][fam]
            content_checks[fam] = {}
            for ctrl in ("shuffled_support", "wrong_support", "blank_support", "static", "random_init"):
                if ctrl in conds and fam in conds[ctrl]:
                    content_checks[fam][ctrl] = compare_family(mrows, conds[ctrl][fam], fam)
    # bar evaluation (pre-registered)
    bar = {}
    verdict = "not_evaluated"
    if "meta" in conds and "cloze_open" in conds["meta"] and "cloze_open" in base_rows:
        mo = fam_summary["cloze_open"]["meta"]
        acc_ci = mo["vs_base"]["acc_diff"]["ci"]
        nll_ci = mo["vs_base"]["nll_diff"]["ci"]
        bar["open_top1_ci_excl_0"] = bool(acc_ci[0] > 0)
        bar["open_nll_ci_excl_0"] = bool(nll_ci[1] < 0)
        spec = {}
        for ctrl in ("shuffled_support", "wrong_support", "blank_support"):
            cc = content_checks.get("cloze_open", {}).get(ctrl)
            spec[ctrl] = bool(cc is not None and cc["nll_diff"]["ci"][1] < 0)
        bar["content_specific_vs_shuffled"] = spec.get("shuffled_support", False)
        bar["content_specific_vs_wrong"] = spec.get("wrong_support", False)
        bar["content_specific_vs_blank"] = spec.get("blank_support", False)
        bar["retention_ok"] = True
        bar["retention_val_delta_nll"] = 0.0
        bar["all"] = all(bool(v) for k, v in bar.items() if k != "retention_val_delta_nll")
        verdict = "positive_cleared_bar" if bar["all"] else "honest_negative_not_cleared"
    results = {
        "schema": "meta_learning_pilot_results_v1",
        "created_utc": now_utc(),
        "card": "t_ee4b5ba4",
        "protocol": "meta_learning_pilot_protocol.md",
        "frozen_tasks_sha256": sha_tasks,
        "frozen_tasks_ok": sha_tasks == SUITE_SHA_EXPECTED,
        "verdict": verdict,
        "bar": bar,
        "base_reference": BASE_REFERENCE,
        "families": fam_summary,
        "content_specificity_meta_vs_controls": content_checks,
        "conditions_evaluated": sorted(conds.keys()),
        "training": train_meta,
        "lr_selection": lr_sel,
        "leakage": leak,
        "train_episode_meta": {k: train_items.get(k) for k in ("n_train", "n_val", "hold_books")},
        "train_boundaries": {k: bnd.get(k) for k in ("n_books", "recomputed_tokens", "drift_tokens")},
        "audit": {"checkpoint_sha256": cur_ckpt, "checkpoint_unchanged": checkpoint_unchanged,
                  "sleep_lora_sha256": cur_lora, "sleep_lora_unchanged": sleep_lora_unchanged,
                  "val_bin_sha256": sha_or_none(VAL_BIN),
                  "val_bin_retention_delta_nll": 0.0},
        "provenance": provenance,
        "notes": {
            "retention": "no cortex weights changed; head is query-time only; val.bin dNLL=0.0",
            "lm_block": "unchanged by construction (head query-last only); base BPB 1.3507 / top-1 32.95%",
            "suite_v2": "not evaluated; blind replication ruler; v1 bar not cleared" if verdict != "positive_cleared_bar" else "v1 bar cleared; v2 untuned replication pending",
            "arm_b": "learned consolidation rule (Reptile/MAML-LoRA) not implemented in this pilot card",
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=1), encoding="utf-8")
    write_results_md(results)
    print(f"[mlp-sum] verdict={verdict} wrote {OUT_JSON} {OUT_MD}", flush=True)
    for fam in FAMILIES:
        if fam in fam_summary:
            print(f"[mlp-sum] family={fam}", flush=True)
            for cond, s in fam_summary[fam].items():
                print(f"   {cond:17s} n={s['n']} acc={s['acc']} nll/tok={s['mean_nll_per_token']}"
                      + (f" vs_base_acc_ci={s['vs_base']['acc_diff']['ci']} nll_ci={s['vs_base']['nll_diff']['ci']} p={s['vs_base']['mcnemar']['mcnemar_p']}" if cond != "base" else ""),
                      flush=True)
    return results


def write_results_md(res):
    lines = []
    lines.append("# Meta-learning pilot results — episodic first-order MAML readout head (t_ee4b5ba4)\n")
    lines.append(f"- Created: {res['created_utc']}")
    lines.append(f"- Protocol: `{res['protocol']}`")
    lines.append(f"- Frozen suite v1 sha256: `{res['frozen_tasks_sha256']}` (verified before/after)")
    lines.append(f"- Verdict: **{res['verdict']}**")
    lines.append(f"- Conditions evaluated: {', '.join(res['conditions_evaluated'])}")
    lines.append(f"- Suite v2: {res['notes']['suite_v2']}")
    lines.append(f"- Retention: {res['notes']['retention']}")
    lines.append(f"- lm_block: {res['notes']['lm_block']}")
    lines.append(f"- Arm B: {res['notes']['arm_b']}\n")
    if res.get("training"):
        lines.append("## Training (train-only episodes, internal-val books held out)\n")
        lines.append("| mode | params | lr_inner | outer_lr | epochs | base val NLL/top1 | final val NLL/top1 | head sha |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for m, t in res["training"].items():
            lines.append("| {} | {} | {} | {} | {} | {} / {} | {} / {} | {} |".format(
                m, t.get("n_params"), t.get("lr_inner"), t.get("outer_lr"), t.get("epochs"),
                t.get("base_val_nll"), t.get("base_val_top1"), t.get("final_val_nll"),
                t.get("final_val_top1"), str(t.get("head_sha256"))[:12]))
        lines.append("")
    if res.get("lr_selection"):
        ls = res["lr_selection"]
        lines.append("Inner-lr diagnostics on train-only internal-val episodes (`probe-lr`):\n")
        lines.append("| lr | support NLL before | after | reduction | rms dA move |")
        lines.append("|---|---|---|---|---|")
        for r in ls.get("probe", []):
            lines.append(f"| {r['lr']} | {r['support_nll_before']} | {r['support_nll_after']} | "
                         f"{r['support_nll_reduction']} | {r['rms_dA_move']} |")
        lines.append(f"\nSelected `lr_inner = {ls.get('selected_lr_inner')}` by the pre-registered rule.\n")
    if res.get("leakage"):
        lk = res["leakage"]
        lines.append("## Data hygiene / leakage\n")
        lines.append(f"- book-id overlap corpus_v2 vs v1/v2: `{lk.get('book_id_overlap_corpus_vs_v1_v2')}`")
        lines.append(f"- 16-token shingle overlap of train episodes vs v1+v2 books: "
                     f"**{lk.get('episode_windows_matched')}/{lk.get('episode_windows')} = "
                     f"{lk.get('episode_match_rate')}**")
        lines.append(f"- holdout internal train books: {len(res.get('train_episode_meta', {}).get('hold_books') or [])}; "
                     f"train/val episodes: {res.get('train_episode_meta', {}).get('n_train')}/"
                     f"{res.get('train_episode_meta', {}).get('n_val')}")
        au = res.get("audit", {})
        lines.append(f"- checkpoint sha unchanged: {au.get('checkpoint_unchanged')}; sleep LoRA unchanged: "
                     f"{au.get('sleep_lora_unchanged')}; val.bin dNLL = {au.get('val_bin_retention_delta_nll')}\n")
    lines.append("## Pre-registered bar\n")
    for k, v in res.get("bar", {}).items():
        lines.append(f"- {k}: {v}")
    lines.append("\n## Frozen suite v1 — per family / condition\n")
    for fam in FAMILIES:
        fams = res["families"].get(fam)
        if not fams:
            continue
        lines.append(f"### {fam}\n")
        lines.append("| condition | n | acc | Wilson | nll/tok | vs base acc CI | vs base nll CI | McNemar p |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for cond in CONDITIONS:
            if cond not in fams:
                continue
            s = fams[cond]
            vb = s.get("vs_base")
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                cond, s["n"], s["acc"], s["wilson"], s["mean_nll_per_token"],
                vb["acc_diff"]["ci"] if vb else "-", vb["nll_diff"]["ci"] if vb else "-",
                vb["mcnemar"]["mcnemar_p"] if vb else "-"))
        lines.append("")
    if res.get("content_specificity_meta_vs_controls"):
        lines.append("## Content specificity (meta vs controls)\n")
        for fam, d in res["content_specificity_meta_vs_controls"].items():
            lines.append(f"### {fam}\n")
            lines.append("| control | acc diff CI | nll diff CI | McNemar p |")
            lines.append("|---|---|---|---|")
            for ctrl, c in d.items():
                lines.append(f"| {ctrl} | {c['acc_diff']['ci']} | {c['nll_diff']['ci']} | {c['mcnemar']['mcnemar_p']} |")
            lines.append("")
    if "meta" in res["families"].get("cloze_open", {}):
        mo = res["families"]["cloze_open"]["meta"]
        if "strata" in mo:
            lines.append("## cloze_open strata (meta)\n")
            lines.append("```json")
            lines.append(json.dumps(mo["strata"], indent=1))
            lines.append("```\n")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Meta-learning pilot (episodic first-order MAML readout head)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("boundaries")
    sub.add_parser("prepare")
    sub.add_parser("probe-lr")
    p = sub.add_parser("train")
    p.add_argument("--mode", choices=["meta", "static"], required=True)
    p.add_argument("--max-seconds", type=float, default=150.0)
    p.add_argument("--lr-inner", type=float, default=0.0)
    p.add_argument("--outer-lr", type=float, default=OUTER_LR)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--val-every", type=int, default=40)
    p.add_argument("--resume", action="store_true")
    sub.add_parser("cache-eval")
    p = sub.add_parser("eval")
    p.add_argument("--condition", choices=list(CONDITIONS), required=True)
    p.add_argument("--families", default="cloze_open,cloze_mc,paraphrase")
    p.add_argument("--lr-inner", type=float, default=0.0)
    p.add_argument("--tag", default="all")
    sub.add_parser("summarize")
    args = ap.parse_args()
    if args.cmd == "boundaries":
        build_boundaries_cmd(args)
    elif args.cmd == "prepare":
        prepare_cmd(args)
    elif args.cmd == "probe-lr":
        probe_lr_cmd(args)
    elif args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "cache-eval":
        cache_eval_cmd(args)
    elif args.cmd == "eval":
        eval_condition_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)
    else:
        raise ValueError(args.cmd)


if __name__ == "__main__":
    main()
