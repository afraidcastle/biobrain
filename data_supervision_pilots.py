#!/usr/bin/env python3
"""data_supervision_pilots.py — train-only data/supervision ceiling pilots (card t_a61c83cc).

Pre-registered protocol: `data_supervision_pilots_protocol.md`.

Arm A: explicit next-2/next-4 auxiliary prediction heads (tied-embedding residual heads,
525,824 added params) jointly trained with next-token CE vs an equal-token / equal-wall-clock
next-token-only continuation of the published 33.69M 16k cortex.

Arm B: soft top-k teacher distillation from GPT-2-124M (local HF cache) on the same
train-only tokens, with a documented byte-boundary tokenizer alignment; controls are
shuffled-position and blank (uniform-over-support) teacher targets.

All conditions are retention-guarded full fine-tunes from the merged baseline state
(best.pt + sleep_lora.pt), evaluated on frozen general-semantics suite v1 with paired
book-cluster bootstrap CIs, exact McNemar, Wilson CIs, MDE and strata. Suite v2 is a blind
replication ruler and is never read or trained on here.

Subcommands:
  windows        deterministic 1,000x16 train-only window stream + book-id check
  leakage        16-token shingle overlap of the window stream vs frozen v1/v2 books
  probe-timing   30-step NTP vs MTP step times -> steps_short for equal-wall-clock control
  cache-teacher  precompute GPT-2 top-k aligned targets for the window stream (resumable)
  train          train one condition (resumable, capped wall clock per run)
  guard          exact trainer-val retention check + rollback on failure
  eval           frozen suite v1 evaluation (4 families) for one condition
  summarize      merge evals, paired stats, pre-registered bars, results JSON + MD
"""
from __future__ import annotations

import argparse
import json
import math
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

ART = ROOT / "runs" / "metal_16k" / "data_supervision"
TEACHER_CACHE = ART / "teacher_cache"
GUARDS = ART / "guards"
EVALS = ART / "evals"
REJECTED = ART / "rejected"
WINDOWS_PATH = ART / "windows.json"
LEAKAGE_PATH = ART / "leakage.json"
TIMING_PATH = ART / "timing.json"
BASE_VAL_PATH = ART / "base_val.json"

OUT_JSON = ROOT / "data_supervision_pilots_results.json"
OUT_MD = ROOT / "data_supervision_pilots_results.md"

SEED = 20261223
DATA_SEED = 20261223
D_MODEL = 512
VOCAB = 16384
CTX = 256
BATCH = 16
STEPS = 1000
LR = 3e-5
WARMUP = 20
WD = 0.1
BETA1, BETA2 = 0.9, 0.95
GRAD_CLIP = 1.0
ANCHOR = 1e-3
MTP_ALPHA = 0.2
DISTILL_BETA = 0.5
TOPK = 32
MASS_THRESH = 0.5
GUARD_TOL = 0.02
VAL_CTX = 256
VAL_EVAL_BATCHES = 30
VAL_BATCH = 192
VAL_EVAL_CHUNK = 48
TOKEN_FREQ_N = 12_000_000
PROBE_WARMUP = 5
PROBE_STEPS = 30

CONDITIONS = ("ft_ntp", "ft_ntp_short", "ft_mtp", "ft_distill", "ft_distill_shuffled",
              "ft_distill_blank")
DISTILL_CONDITIONS = ("ft_distill", "ft_distill_shuffled", "ft_distill_blank")
MTP_CONDITIONS = ("ft_mtp",)
FAMILIES = ("cloze_open", "cloze_mc", "paraphrase", "lm_block")

V1_BOOK_IDS = (24, 82, 121, 144, 62, 165)
V2_BOOK_IDS = (77, 222, 269, 166, 95, 326, 130, 168, 365, 1122, 383, 790)
SUITE_SHA_EXPECTED = "d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c"
V2_SHA_EXPECTED = "f90ccbeafe84a0bcf84dfb39ed7e2c2cf07adb7ff9491d4ba080e187fa1c9e25"

BASE_REFERENCE = {
    "cloze_open": {"n": 144, "correct": 4, "mean_nll_per_token": 6.4178},
    "cloze_mc": {"n": 144, "correct": 104, "mean_nll_per_token": 6.4178},
    "paraphrase": {"n": 144, "correct": 0, "mean_nll_per_token": 11.5577},
    "lm_block": {"n_blocks": 12, "bpb": 1.3507, "top1": 0.3295},
}

TEACHER_META = {
    "model_id": "gpt2",
    "family": "GPT-2 124M (OpenAI)",
    "params": 124439808,
    "config": {"n_layer": 12, "n_embd": 768, "n_head": 12, "vocab_size": 50257,
               "n_positions": 1024},
    "local_files_only": True,
    "revision": "main",
    "snapshot": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "license": "MIT (HF model card gpt2; OpenAI GPT-2 modified MIT release)",
    "prompt_templates": None,
    "sampling": None,
    "use": "next-token top-k logits on train-only text only; no generated text",
}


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


# ------------------------------------------------------------------- windows
def sample_windows(ranges, steps, batch, seed, accept_fn=None):
    """Deterministically sample `steps` x `batch` window offsets inside book ranges.

    `ranges` is a list of (book_id, start_offset, end_offset_exclusive) valid contiguous
    start offsets (window fits inside the book). Returns list of steps, each a list of
    [offset, book_id]. Same seed -> identical stream for every condition. Windows for
    which accept_fn(offset) is False (e.g. contains a frozen-book 16-token shingle) are
    redrawn deterministically from the same RNG.
    """
    lens = np.asarray([max(0, e - s) for _, s, e in ranges], dtype=np.float64)
    probs = lens / lens.sum()
    rng = np.random.default_rng(int(seed))
    out = []
    rejected = 0
    for _ in range(int(steps)):
        rows = []
        bis = rng.choice(len(ranges), size=int(batch), p=probs)
        for bi in bis:
            bid, s, e = ranges[int(bi)]
            for _try in range(1000):
                off = int(rng.integers(int(s), int(e)))
                if accept_fn is None or accept_fn(off):
                    rows.append([off, int(bid)])
                    break
                rejected += 1
            else:
                raise RuntimeError("could not sample a clean window")
        out.append(rows)
    return out, rejected


def load_boundaries_ranges():
    data = json.loads(BOUNDARIES.read_text(encoding="utf-8"))
    ranges = []
    for b in data["boundaries"]:
        s = int(b["tok_start"])
        e = int(b["tok_end"]) - CTX + 1   # exclusive start range: last valid start = tok_end - CTX
        if e > s:
            ranges.append((int(b["book_id"]), s, e))
    return data, ranges


def windows_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    bdata, ranges = load_boundaries_ranges()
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

    steps, n_rejected = sample_windows(ranges, STEPS, BATCH, DATA_SEED, accept_fn=window_clean)
    # book-id disjointness check
    cmeta = json.loads(CORPUS_META.read_text(encoding="utf-8"))
    used = set(int(x) for x in cmeta["train_ids"]) | set(int(x) for x in cmeta["val_ids"]) | \
        set(int(x) for x in cmeta["stream_ids"])
    forbidden = set(V1_BOOK_IDS) | set(V2_BOOK_IDS)
    overlap = sorted(used & forbidden)
    used_books = sorted({int(b) for step in steps for _, b in step})
    payload = {
        "schema": "data_supervision_windows_v1",
        "created_utc": now_utc(),
        "seed": DATA_SEED,
        "batch": BATCH,
        "ctx": CTX,
        "steps": STEPS,
        "n_windows": STEPS * BATCH,
        "n_token_positions": STEPS * BATCH * (CTX - 1),
        "n_books_used": len(used_books),
        "n_rejected_frozen_shingle_windows": int(n_rejected),
        "shingle_k_rejection": 16,
        "book_id_overlap_corpus_vs_v1_v2": overlap,
        "boundaries_sha256": gs.sha256_file(BOUNDARIES),
        "boundaries_drift_tokens": bdata.get("drift_tokens"),
        "steps_data": steps,
    }
    WINDOWS_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[dsp-win] wrote {WINDOWS_PATH} windows={STEPS * BATCH} books={len(used_books)} "
          f"rejected_shingle_windows={n_rejected} overlap={overlap}", flush=True)
    if overlap:
        raise RuntimeError(f"forbidden book ids present in corpus_v2: {overlap}")
    return payload


def load_windows():
    if not WINDOWS_PATH.exists():
        raise FileNotFoundError(f"missing {WINDOWS_PATH}; run `windows` first")
    return json.loads(WINDOWS_PATH.read_text(encoding="utf-8"))


# ------------------------------------------------------------------- leakage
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
    shingles = []
    missing = []
    for bid in V1_BOOK_IDS:
        p = ROOT / "data" / "general_semantics_books" / f"pg{bid}.ids.npy"
        if not p.exists():
            missing.append(str(p))
            continue
        shingles.append(window_hashes(np.load(p), k))
    for bid in V2_BOOK_IDS:
        p = ROOT / "data" / "general_semantics_books_v2" / f"pg{bid}.ids.npy"
        if not p.exists():
            missing.append(str(p))
            continue
        shingles.append(window_hashes(np.load(p), k))
    if shingles:
        arr = np.unique(np.concatenate(shingles)).astype(np.uint64)
    else:
        arr = np.zeros(0, dtype=np.uint64)
    return arr, missing


def leakage_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    win = load_windows()
    cm = json.loads(CORPUS_META.read_text(encoding="utf-8"))
    used = set(int(x) for x in cm["train_ids"]) | set(int(x) for x in cm["val_ids"]) | \
        set(int(x) for x in cm["stream_ids"])
    overlap = sorted(used & (set(V1_BOOK_IDS) | set(V2_BOOK_IDS)))
    shingle_arr, missing = collect_frozen_shingles(16)
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    total = 0
    matched = 0
    matched_windows = 0
    t0 = time.time()
    for si, step in enumerate(win["steps_data"]):
        for off, _bid in step:
            arr = np.asarray(mm[int(off):int(off) + CTX], dtype=np.uint64)
            ws = window_hashes(arr, 16)
            total += len(ws)
            if len(ws) and len(shingle_arr):
                pos = np.searchsorted(shingle_arr, ws)
                pos = np.clip(pos, 0, len(shingle_arr) - 1)
                m = int((shingle_arr[pos] == ws).sum())
                if m:
                    matched += m
                    matched_windows += 1
        if (si + 1) % 2000 == 0:
            print(f"[dsp-leak] {si + 1}/{len(win['steps_data'])} steps matched={matched}/{total} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    rep = {
        "created_utc": now_utc(),
        "book_id_overlap_corpus_vs_v1_v2": overlap,
        "v1_book_ids": list(V1_BOOK_IDS),
        "v2_book_ids": list(V2_BOOK_IDS),
        "shingle_k": 16,
        "frozen_shingle_set_size": int(len(shingle_arr)),
        "windows_checked": int(win["n_windows"]),
        "window_windows_total": int(total),
        "window_windows_matched": int(matched),
        "window_match_rate": round(matched / max(total, 1), 8),
        "windows_with_any_match": int(matched_windows),
        "missing_book_files": missing,
        "elapsed_s": round(time.time() - t0, 1),
    }
    LEAKAGE_PATH.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"[dsp-leak] id_overlap={overlap} matched={matched}/{total} rate={rep['window_match_rate']} "
          f"missing={len(missing)} wrote {LEAKAGE_PATH}", flush=True)
    if overlap:
        raise RuntimeError(f"forbidden book ids present in corpus_v2: {overlap}")
    return rep


# --------------------------------------------------------------- model helpers
def lora_delta_weight(A: torch.Tensor, B: torch.Tensor, scale: float) -> torch.Tensor:
    """Delta weight [out, in] for LoRALinear y = base(x) + scale * (x A) B."""
    return ((A.float() @ B.float()) * float(scale)).t()


def merge_lora_weights(model, lora_path):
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


def load_merged_base(device, train: bool = False):
    from cortex_v2 import OwnCortex
    c = OwnCortex(CKPT, device=device, auto_lora=False)
    model = c.model
    info = merge_lora_weights(model, LORA)
    del c
    model.requires_grad_(bool(train))
    model = model.to(device)
    model.train(bool(train))
    return model, info


class MTPHead(nn.Module):
    """Explicit next-k auxiliary head with tied-embedding output projection."""

    def __init__(self, d: int = D_MODEL):
        super().__init__()
        self.W = nn.Parameter(torch.eye(d))
        self.b = nn.Parameter(torch.zeros(d))

    def logits(self, h, E):
        return (h @ self.W + self.b) @ E.t()

    @staticmethod
    def n_params(d: int = D_MODEL) -> int:
        return int(d * d + d)


def mtp_aux_losses(h, x, heads, E):
    """Next-2 and next-4 CE from hidden h [B,T-1,d] (positions 0..T-2) and tokens x [B,T]."""
    T = x.shape[1]
    l2 = F.cross_entropy(heads[2].logits(h[:, :T - 2], E).reshape(-1, VOCAB), x[:, 2:].reshape(-1))
    l4 = F.cross_entropy(heads[4].logits(h[:, :T - 4], E).reshape(-1, VOCAB), x[:, 4:].reshape(-1))
    return l2, l4


def soft_ce_support(logits_flat, sup, q, chunk: int = 512):
    """Mean over rows of logZ - sum_k q_k logit[s_k] on a support-restricted target."""
    N = int(logits_flat.shape[0])
    if N == 0:
        return logits_flat.sum() * 0.0
    sup_c = sup.clamp(min=0)
    tot = 0.0
    for s in range(0, N, int(chunk)):
        e = min(N, s + int(chunk))
        lb = logits_flat[s:e].float()
        logz = torch.logsumexp(lb, dim=-1)
        sl = torch.gather(lb, 1, sup_c[s:e])
        tot = tot + (logz - (q[s:e] * sl).sum(-1)).sum()
    return tot / N


def build_distill_targets(cache, cond: str, step: int):
    """Return (row, pos, sup, q) tensors for a distill condition from one cached step."""
    row = cache["row"].long()
    pos = cache["pos"].long()
    sup = cache["sup"].long().clone()
    prob = cache["prob"].float().clone()
    if row.numel() == 0:
        return row, pos, sup, prob
    if cond == "ft_distill_shuffled":
        for r in torch.unique(row).tolist():
            idx = (row == r).nonzero(as_tuple=False).squeeze(1)
            n = int(idx.numel())
            if n > 1:
                off = 1 + (int(step) * 131 + int(r) * 17) % (n - 1)
                sup[idx] = sup[idx].roll(off, dims=0)
                prob[idx] = prob[idx].roll(off, dims=0)
    elif cond == "ft_distill_blank":
        valid = (sup >= 0).float()
        cnt = valid.sum(-1, keepdim=True).clamp(min=1.0)
        prob = valid / cnt
    return row, pos, sup, prob


# ------------------------------------------------------------- tokenizer bytes
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def token_byte_strings(backend_tok):
    """Exact byte string of every token id for a byte-level BPE tokenizers.Tokenizer."""
    u2b = {v: k for k, v in bytes_to_unicode().items()}
    out = []
    for i in range(backend_tok.get_vocab_size()):
        s = backend_tok.id_to_token(i)
        if s is None:
            out.append(b"")
            continue
        buf = bytearray()
        ok = True
        for ch in s:
            if ch in u2b:
                buf.append(u2b[ch])
            else:
                ok = False
                break
        if not ok:
            buf = bytearray(backend_tok.decode([i]).encode("utf-8"))
        out.append(bytes(buf))
    return out


def boundary_pairs(student_byte_lens, teacher_byte_lens):
    """Pairs (student_pos, teacher_pos) whose *next-token* byte boundaries coincide."""
    s_off = np.concatenate([[0], np.cumsum(np.asarray(student_byte_lens, dtype=np.int64))])
    t_off = np.concatenate([[0], np.cumsum(np.asarray(teacher_byte_lens, dtype=np.int64))])
    tmap = {int(t_off[j + 1]): j for j in range(len(teacher_byte_lens) - 1)}
    pairs = []
    for i in range(len(student_byte_lens) - 1):
        j = tmap.get(int(s_off[i + 1]))
        if j is not None:
            pairs.append((i, j))
    return pairs


def find_teacher_snapshot():
    base = Path.home() / ".cache" / "huggingface" / "hub" / "models--gpt2" / "snapshots"
    cands = sorted(p for p in base.glob("*") if (p / "tokenizer.json").exists() and
                   (p / "config.json").exists())
    if not cands:
        raise FileNotFoundError(f"gpt2 snapshot not found under {base}")
    return cands[0]


# --------------------------------------------------------------- teacher cache
def cache_teacher_cmd(args):
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
    ART.mkdir(parents=True, exist_ok=True)
    TEACHER_CACHE.mkdir(parents=True, exist_ok=True)
    win = load_windows()
    start = int(args.start_step)
    end = min(int(args.end_step), len(win["steps_data"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stu_tok = Tokenizer.from_file(str(TOK_PATH))
    stub = token_byte_strings(stu_tok)
    if len(stub) != VOCAB:
        raise RuntimeError(f"student byte table size {len(stub)} != {VOCAB}")
    stu_b2id = {}
    for i, b in enumerate(stub):
        stu_b2id.setdefault(b, i)
    snap = find_teacher_snapshot()
    ttok = Tokenizer.from_file(str(snap / "tokenizer.json"))
    ttb = token_byte_strings(ttok)
    tvocab = len(ttb)
    lut = np.full(tvocab, -1, dtype=np.int32)
    for i, b in enumerate(ttb):
        sid = stu_b2id.get(b)
        if sid is not None:
            lut[i] = sid
    t0 = time.time()
    print(f"[dsp-teach] snapshot={snap.name} vocab={tvocab} student_overlap={int((lut >= 0).sum())} "
          f"steps {start}..{end} max_seconds={args.max_seconds}", flush=True)
    tmodel = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True,
                                                  dtype=torch.float16).to(device).eval()
    eos = ttok.token_to_id("<|endoftext|>") if ttok.token_to_id("<|endoftext|>") is not None else 50256
    mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    stats_path = TEACHER_CACHE / "_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    else:
        stats = {"windows": 0, "windows_skipped": 0, "student_positions": 0,
                 "aligned_positions": 0, "kept_positions": 0, "mass_sum": 0.0,
                 "steps_done": [], "created_utc": now_utc(), "teacher": TEACHER_META,
                 "topk": TOPK, "mass_threshold": MASS_THRESH}
    done = set(int(x) for x in stats.get("steps_done", []))
    last_step = None
    for s in range(start, end):
        if s in done:
            continue
        if time.time() - t0 >= float(args.max_seconds):
            print(f"[dsp-teach] time cap at step {s}", flush=True)
            break
        rows = win["steps_data"][s]
        texts, tids_list, stu_lens_list, t_lens_list, valid_rows = [], [], [], [], []
        batch_text_bytes = []
        for ri, (off, _bid) in enumerate(rows):
            ids = [int(x) for x in mm[int(off):int(off) + CTX]]
            sbytes = b"".join(stub[i] for i in ids)
            try:
                text = sbytes.decode("utf-8")
                tbytes = text.encode("utf-8")
            except UnicodeDecodeError:
                stats["windows_skipped"] += 1
                continue
            if tbytes != sbytes:
                stats["windows_skipped"] += 1
                continue
            tenc = ttok.encode(text, add_special_tokens=False).ids
            if not tenc or len(tenc) > 1024:
                stats["windows_skipped"] += 1
                continue
            tb = b"".join(ttb[i] for i in tenc)
            if tb != tbytes:
                stats["windows_skipped"] += 1
                continue
            texts.append(text)
            tids_list.append(tenc)
            stu_lens_list.append([len(stub[i]) for i in ids])
            t_lens_list.append([len(ttb[i]) for i in tenc])
            valid_rows.append(ri)
        if not tids_list:
            torch.save({"step": s, "row": torch.zeros(0, dtype=torch.int16),
                        "pos": torch.zeros(0, dtype=torch.int16),
                        "sup": torch.zeros((0, 1), dtype=torch.int16),
                        "prob": torch.zeros((0, 1), dtype=torch.float16)}, TEACHER_CACHE / f"step_{s:04d}.pt")
            done.add(s); last_step = s
            continue
        L = max(len(t) for t in tids_list)
        B = len(tids_list)
        input_ids = torch.full((B, L), int(eos), dtype=torch.long, device=device)
        attn = torch.zeros((B, L), dtype=torch.long, device=device)
        for r, tenc in enumerate(tids_list):
            input_ids[r, :len(tenc)] = torch.as_tensor(tenc, dtype=torch.long, device=device)
            attn[r, :len(tenc)] = 1
        pos_ids = (attn.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            logits = tmodel(input_ids=input_ids, attention_mask=attn, position_ids=pos_ids).logits
        # chunked top-k + logsumexp over positions
        topv = np.zeros((B, L, TOPK), dtype=np.float32)
        topi = np.zeros((B, L, TOPK), dtype=np.int64)
        pchunk = 64
        for a in range(0, L, pchunk):
            b = min(L, a + pchunk)
            lg = logits[:, a:b].float()
            logz = torch.logsumexp(lg, dim=-1, keepdim=True)
            tv, ti = torch.topk(lg, TOPK, dim=-1)
            probs = torch.exp(tv - logz)
            topv[:, a:b] = probs.cpu().numpy()
            topi[:, a:b] = ti.cpu().numpy()
        del logits
        out_row, out_pos, out_sup, out_prob = [], [], [], []
        for r in range(B):
            ri = valid_rows[r]
            slens = stu_lens_list[r]
            tlens = t_lens_list[r]
            pairs = boundary_pairs(slens, tlens)
            stats["student_positions"] += len(slens) - 1
            stats["aligned_positions"] += len(pairs)
            for i, j in pairs:
                t_ids = topi[r, j]
                mapped = lut[t_ids]
                keep = mapped >= 0
                if not keep.any():
                    continue
                sids = mapped[keep]
                pr = topv[r, j][keep]
                # aggregate duplicate student ids
                uniq = {}
                for sid, p in zip(sids.tolist(), pr.tolist()):
                    uniq[int(sid)] = uniq.get(int(sid), 0.0) + float(p)
                mass = sum(uniq.values())
                if mass < MASS_THRESH or not uniq:
                    continue
                ids_sorted = sorted(uniq.keys(), key=lambda k: -uniq[k])[:TOPK]
                probs_sorted = [uniq[k] for k in ids_sorted]
                tot = sum(probs_sorted)
                if tot <= 0:
                    continue
                K = len(ids_sorted)
                row_sup = np.full(TOPK, -1, dtype=np.int16)
                row_prob = np.zeros(TOPK, dtype=np.float16)
                row_sup[:K] = np.asarray(ids_sorted, dtype=np.int16)
                row_prob[:K] = (np.asarray(probs_sorted) / tot).astype(np.float16)
                out_row.append(int(ri)); out_pos.append(int(i))
                out_sup.append(row_sup); out_prob.append(row_prob)
                stats["kept_positions"] += 1
                stats["mass_sum"] += float(mass)
        payload = {
            "step": int(s),
            "row": torch.tensor(out_row, dtype=torch.int16) if out_row else torch.zeros(0, dtype=torch.int16),
            "pos": torch.tensor(out_pos, dtype=torch.int16) if out_pos else torch.zeros(0, dtype=torch.int16),
            "sup": torch.tensor(np.stack(out_sup), dtype=torch.int16) if out_sup else torch.zeros((0, TOPK), dtype=torch.int16),
            "prob": torch.tensor(np.stack(out_prob), dtype=torch.float16) if out_prob else torch.zeros((0, TOPK), dtype=torch.float16),
        }
        torch.save(payload, TEACHER_CACHE / f"step_{s:04d}.pt")
        stats["windows"] += len(rows)
        if s not in stats["steps_done"]:
            stats["steps_done"].append(int(s))
        done.add(s)
        last_step = s
        if (s + 1) % 25 == 0 or s == end - 1:
            stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")
            kept = stats["kept_positions"]
            print(f"[dsp-teach] step {s} ({time.time() - t0:.1f}s) windows={stats['windows']} "
                  f"aligned={stats['aligned_positions']} kept={kept} "
                  f"mean_mass={stats['mass_sum'] / max(kept, 1):.3f}", flush=True)
    stats["updated_utc"] = now_utc()
    stats["completed_steps"] = len(stats["steps_done"])
    stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(f"[dsp-teach] done run; steps_done={len(stats['steps_done'])}/{len(win['steps_data'])} "
          f"last={last_step} elapsed={time.time() - t0:.1f}s", flush=True)
    del tmodel
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return stats


# ------------------------------------------------------------- training pieces
def lr_at_step(step_index: int) -> float:
    """step_index 0-based; linear warmup from 0.1*lr over WARMUP steps then constant."""
    t = int(step_index) + 1
    if t < WARMUP:
        return LR * (0.1 + 0.9 * float(t) / float(WARMUP))
    return LR


def save_train_ckpt(path, model, heads, opt, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "condition": state["condition"],
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "heads": {str(k): {kk: vv.detach().cpu() for kk, vv in h.state_dict().items()}
                  for k, h in heads.items()},
        "opt": opt.state_dict(),
        "state": dict(state),
        "config": {"lr": LR, "warmup": WARMUP, "batch": BATCH, "ctx": CTX, "seed": SEED,
                   "weight_decay": WD, "anchor": ANCHOR, "mtp_alpha": MTP_ALPHA,
                   "distill_beta": DISTILL_BETA, "steps": STEPS},
    }
    torch.save(payload, path)


def probe_timing_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    out = {}
    for mode in ("ntp", "mtp"):
        seed_all(SEED)
        model, _info = load_merged_base(device, train=True)
        E = model.tok_emb.weight
        p0 = {n: p.detach().clone() for n, p in model.named_parameters()}
        heads = {k: MTPHead().to(device) for k in (2, 4)} if mode == "mtp" else {}
        params = list(model.parameters()) + [p for h in heads.values() for p in h.parameters()]
        opt = torch.optim.AdamW(params, lr=LR, betas=(BETA1, BETA2), weight_decay=WD)
        rng = np.random.default_rng(SEED + 999)
        times = []
        for s in range(PROBE_WARMUP + PROBE_STEPS):
            offs = rng.integers(0, len(tr) - CTX - 1, size=BATCH)
            xs = np.stack([tr[int(o):int(o) + CTX] for o in offs]).astype(np.int64)
            x = torch.from_numpy(xs).to(device)
            t0 = time.time()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                logits, ce, h = model(x[:, :-1], x[:, 1:])
                loss = ce
                if mode == "mtp":
                    l2, l4 = mtp_aux_losses(h, x, heads, E)
                    loss = loss + MTP_ALPHA * (l2 + l4)
            anchor = ANCHOR * sum(((p - p0[n]) ** 2).sum() for n, p in model.named_parameters())
            opt.zero_grad(set_to_none=True)
            (loss + anchor).backward()
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            if s >= PROBE_WARMUP:
                times.append(time.time() - t0)
        out[mode] = {"mean_step_s": round(float(np.mean(times)), 5),
                     "median_step_s": round(float(np.median(times)), 5),
                     "n_timed": len(times)}
        print(f"[dsp-time] {mode} mean {out[mode]['mean_step_s']:.4f}s median "
              f"{out[mode]['median_step_s']:.4f}s", flush=True)
        del model, opt, heads, p0
        if device.type == "cuda":
            torch.cuda.empty_cache()
    ratio = out["mtp"]["mean_step_s"] / max(out["ntp"]["mean_step_s"], 1e-9)
    steps_short = int(math.floor(STEPS * out["ntp"]["mean_step_s"] / max(out["mtp"]["mean_step_s"], 1e-9)))
    payload = {
        "created_utc": now_utc(),
        "probe_warmup": PROBE_WARMUP,
        "probe_steps": PROBE_STEPS,
        "ntp": out["ntp"], "mtp": out["mtp"],
        "mtp_slowdown": round(ratio, 4),
        "rule": "steps_short = floor(STEPS * t_step(ntp) / t_step(mtp))",
        "steps_short": int(steps_short),
        "tokens_per_step": BATCH * CTX,
        "tokens": {"ntp": BATCH * CTX * STEPS, "ntp_short": BATCH * CTX * steps_short,
                   "mtp": BATCH * CTX * STEPS},
    }
    TIMING_PATH.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[dsp-time] slowdow={ratio:.3f} steps_short={steps_short} wrote {TIMING_PATH}", flush=True)
    return payload


def train_cmd(args):
    cond = args.condition
    if cond not in CONDITIONS:
        raise ValueError(f"unknown condition {cond}")
    ART.mkdir(parents=True, exist_ok=True)
    target_steps = int(STEPS)
    timing = None
    if cond == "ft_ntp_short":
        if not TIMING_PATH.exists():
            raise RuntimeError(f"missing {TIMING_PATH}; run `probe-timing` first")
        timing = json.loads(TIMING_PATH.read_text(encoding="utf-8"))
        target_steps = int(timing["steps_short"])
    if cond in DISTILL_CONDITIONS:
        missing = [s for s in range(target_steps)
                   if not (TEACHER_CACHE / f"step_{s:04d}.pt").exists()]
        if missing:
            raise RuntimeError(f"teacher cache incomplete: {len(missing)} missing, first {missing[:5]}")
    win = load_windows()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(SEED)
    model, merge_info = load_merged_base(device, train=True)
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("expected tied embedding/head weights")
    E = model.tok_emb.weight
    p0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    heads = {}
    if cond in MTP_CONDITIONS:
        heads = {k: MTPHead().to(device) for k in (2, 4)}
    params = list(model.parameters()) + [p for h in heads.values() for p in h.parameters()]
    if not args.resume:
        for g in params:
            pass
    opt = torch.optim.AdamW(params, lr=LR, betas=(BETA1, BETA2), weight_decay=WD)
    state = {
        "condition": cond, "step": 0, "target_steps": int(target_steps), "completed": False,
        "history": [], "train_seconds": 0.0, "tokens_seen": 0, "seed": SEED,
        "batch": BATCH, "ctx": CTX, "lr": LR, "warmup": WARMUP,
        "n_backbone_params": int(sum(p.numel() for p in model.parameters())),
        "n_added_params": int(sum(p.numel() for h in heads.values() for p in h.parameters())),
        "merge_info": merge_info,
    }
    ckpt_path = ART / cond / "ckpt.pt"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if heads:
            for k in heads:
                heads[k].load_state_dict(ck["heads"][str(k)])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"[dsp-train] resumed {cond} step={state['step']}/{state['target_steps']}", flush=True)
    tr = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    t0 = time.time()
    run_t0 = t0
    print(f"[dsp-train] cond={cond} target_steps={target_steps} batch={BATCH} ctx={CTX} lr={LR} "
          f"added_params={state['n_added_params']} backbone={state['n_backbone_params']} "
          f"max_seconds={args.max_seconds} resume={args.resume}", flush=True)
    while state["step"] < state["target_steps"]:
        if time.time() - run_t0 >= float(args.max_seconds):
            break
        s = int(state["step"])
        offs = [int(row[0]) for row in win["steps_data"][s]]
        xs = np.stack([tr[o:o + CTX] for o in offs]).astype(np.int64)
        x = torch.from_numpy(xs).to(device)
        lr = lr_at_step(s)
        for g in opt.param_groups:
            g["lr"] = lr
        aux = {}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            logits, ce, h = model(x[:, :-1], x[:, 1:])
            loss = ce
            if cond in MTP_CONDITIONS:
                l2, l4 = mtp_aux_losses(h, x, heads, E)
                loss = loss + MTP_ALPHA * (l2 + l4)
                aux = {"ce2": round(float(l2.detach()), 4), "ce4": round(float(l4.detach()), 4)}
            elif cond in DISTILL_CONDITIONS:
                cache = torch.load(TEACHER_CACHE / f"step_{s:04d}.pt", map_location="cpu",
                                   weights_only=False)
                row, pos, sup, q = build_distill_targets(cache, cond, s)
                if row.numel():
                    row_d = row.to(device); pos_d = pos.to(device)
                    sup_d = sup.to(device); q_d = q.to(device)
                    lg_pos = logits[row_d, pos_d]
                    soft = soft_ce_support(lg_pos, sup_d, q_d)
                    loss = loss + DISTILL_BETA * soft
                    aux = {"soft_ce": round(float(soft.detach()), 4), "n_pos": int(row.numel())}
                else:
                    aux = {"soft_ce": None, "n_pos": 0}
        anchor = ANCHOR * sum(((p - p0[n]) ** 2).sum() for n, p in model.named_parameters())
        total = loss + anchor
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        opt.step()
        state["step"] = s + 1
        state["tokens_seen"] = int(state["step"]) * BATCH * CTX
        if state["step"] % args.log_every == 0 or state["step"] == state["target_steps"]:
            rec = {"step": state["step"], "ce": round(float(ce.detach()), 4),
                   "loss_total": round(float(total.detach()), 4),
                   "anchor": round(float(anchor.detach()), 6), "lr": lr,
                   "elapsed_s": round(time.time() - t0, 1), **aux}
            state["history"].append(rec)
            print(f"[dsp-train] {cond} step={state['step']}/{state['target_steps']} "
                  f"ce={rec['ce']:.4f} total={rec['loss_total']:.4f} aux={aux} "
                  f"({rec['elapsed_s']}s)", flush=True)
        if state["step"] % 200 == 0 and state["step"] < state["target_steps"]:
            state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
            save_train_ckpt(ckpt_path, model, heads, opt, state)
            t0 = time.time()
            print(f"[dsp-train] saved resume checkpoint at step {state['step']}", flush=True)
    if state["step"] >= state["target_steps"]:
        state["completed"] = True
    state["train_seconds"] = float(state.get("train_seconds", 0.0)) + (time.time() - t0)
    save_train_ckpt(ckpt_path, model, heads, opt, state)
    out = {
        "created_utc": now_utc(), "condition": cond, "completed": bool(state["completed"]),
        "step": int(state["step"]), "target_steps": int(state["target_steps"]),
        "tokens_seen": int(state["tokens_seen"]),
        "tokens_target": int(state["target_steps"]) * BATCH * CTX,
        "train_seconds": round(float(state["train_seconds"]), 2),
        "tok_per_s": round(float(state["tokens_seen"]) / max(state["train_seconds"], 1e-9), 1),
        "n_backbone_params": state["n_backbone_params"],
        "n_added_params": state["n_added_params"],
        "lr": LR, "warmup": WARMUP, "batch": BATCH, "ctx": CTX, "seed": SEED,
        "anchor": ANCHOR, "mtp_alpha": MTP_ALPHA if cond in MTP_CONDITIONS else None,
        "distill_beta": DISTILL_BETA if cond in DISTILL_CONDITIONS else None,
        "timing": timing,
        "merge_info": state.get("merge_info"),
        "history": state["history"],
        "ckpt_sha256": sha_or_none(ckpt_path),
        "checkpoint_sha256": sha_or_none(CKPT),
        "sleep_lora_sha256": sha_or_none(LORA),
        "train_bin_sha256": sha_or_none(TRAIN_BIN),
        "windows_sha256": sha_or_none(WINDOWS_PATH),
    }
    (ART / cond / "train.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[dsp-train] {cond} step={state['step']}/{state['target_steps']} "
          f"completed={state['completed']} tok/s={out['tok_per_s']} wrote {ART / cond / 'train.json'}",
          flush=True)
    del model, opt, heads
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------- retention guard
def val_starts_grid(n_tokens: int):
    return np.clip(np.linspace(0, max(1, n_tokens - VAL_CTX - 2), VAL_EVAL_BATCHES * VAL_BATCH,
                               dtype=np.int64), 0, max(1, n_tokens - VAL_CTX - 2))


def eval_val_nll(model, val_mm, starts, device, chunk: int = VAL_EVAL_CHUNK):
    model.eval()
    nll, ok, n = 0.0, 0, 0
    with torch.inference_mode():
        for i in range(0, len(starts), int(chunk)):
            ss = starts[i:i + int(chunk)]
            xs = np.stack([val_mm[int(s):int(s) + VAL_CTX] for s in ss]).astype(np.int64)
            ys = np.stack([val_mm[int(s) + 1:int(s) + VAL_CTX + 1] for s in ss]).astype(np.int64)
            x = torch.from_numpy(xs).to(device)
            y = torch.from_numpy(ys).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                logits, loss, _ = model(x, y)
            nll += float(loss) * y.numel()
            ok += int((logits.argmax(-1) == y).sum())
            n += int(y.numel())
    model.train()
    return {"val_nll": nll / max(n, 1), "val_top1": ok / max(n, 1), "n_tokens": int(n)}


def guard_accept(delta: float, tol: float = GUARD_TOL) -> bool:
    return bool(float(delta) <= float(tol) + 1e-12)


def guard_cmd(args):
    cond = args.condition
    ART.mkdir(parents=True, exist_ok=True)
    GUARDS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    starts = val_starts_grid(len(val))
    model, _info = load_merged_base(device, train=False)
    if cond in CONDITIONS:
        ckpt_path = ART / cond / "ckpt.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"missing checkpoint {ckpt_path}")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not ck["state"].get("completed", False):
            raise RuntimeError(f"{cond} training not completed at step {ck['state'].get('step')}")
        model.load_state_dict(ck["model"])
        if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
            raise RuntimeError("tied weights broken after load_state_dict")
    t0 = time.time()
    cur = eval_val_nll(model, val, starts, device)
    el = round(time.time() - t0, 1)
    prov = {
        "checkpoint_sha256": sha_or_none(CKPT),
        "sleep_lora_sha256": sha_or_none(LORA),
        "val_bin_sha256": sha_or_none(VAL_BIN),
        "val_eval_batches": VAL_EVAL_BATCHES, "val_batch": VAL_BATCH,
        "val_chunk": VAL_EVAL_CHUNK, "val_ctx": VAL_CTX,
        "n_starts": int(len(starts)),
    }
    if cond == "base":
        base = {"created_utc": now_utc(), "condition": "base",
                "val_nll": round(cur["val_nll"], 6), "val_top1": round(cur["val_top1"], 5),
                "n_tokens": cur["n_tokens"], "elapsed_s": el, "provenance": prov}
        BASE_VAL_PATH.write_text(json.dumps(base, indent=1), encoding="utf-8")
        print(f"[dsp-guard] base val_nll={base['val_nll']:.6f} top1={base['val_top1']:.4f} "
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
    rec = {
        "created_utc": now_utc(), "condition": cond,
        "val_nll": round(cur["val_nll"], 6), "val_top1": round(cur["val_top1"], 5),
        "base_val_nll": round(float(base["val_nll"]), 6),
        "delta_val_nll": round(float(delta), 6), "tolerance": GUARD_TOL,
        "accepted": bool(accepted), "rolled_back": bool(not accepted),
        "n_tokens": cur["n_tokens"], "elapsed_s": el,
        "train": train_meta, "provenance": prov,
    }
    GUARDS.mkdir(parents=True, exist_ok=True)
    (GUARDS / f"guard_{cond}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    if not accepted:
        REJECTED.mkdir(parents=True, exist_ok=True)
        src = ART / cond / "ckpt.pt"
        if src.exists():
            src.replace(REJECTED / f"{cond}_ckpt.pt")
        print(f"[dsp-guard] {cond} REJECTED delta={delta:+.6f} > {GUARD_TOL}; rolled back", flush=True)
    else:
        print(f"[dsp-guard] {cond} accepted delta={delta:+.6f} val_nll={cur['val_nll']:.6f} ({el}s)",
              flush=True)
    return rec


# ----------------------------------------------------------- frozen v1 evaluator
class ModelScorer:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.ctx = CTX

    def _logits(self, ids):
        ids = [int(x) for x in ids]
        if not ids:
            raise ValueError("empty forward input")
        if len(ids) > self.ctx:
            raise ValueError(f"forward input {len(ids)} > ctx {self.ctx}")
        with torch.inference_mode():
            _h, lg = self.model.hidden_logits(ids)
        return lg.float().cpu()

    def prompt_last_logp(self, pid):
        return torch.log_softmax(self._logits(pid)[-1], dim=-1)

    def score_span(self, pid, aid):
        pid = [int(x) for x in pid]
        aid = [int(x) for x in aid]
        seq = pid + aid[:-1]
        logits = self._logits(seq)
        sl = logits[len(pid) - 1: len(pid) - 1 + len(aid)]
        logp = torch.log_softmax(sl, dim=-1)
        nll = float(-sum(float(logp[i, t]) for i, t in enumerate(aid)))
        am = logp.argmax(-1).tolist()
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
                logits = self._logits(seq)[len(pid) - 1: len(pid) - 1 + len(cid)]
                logp = torch.log_softmax(logits, dim=-1)
                nll = float(-sum(float(logp[i, t]) for i, t in enumerate(cid)))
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
            row = {
                "id": t["id"], "book": t["book"], "item_id": t.get("item_id"),
                "correct": r["span_exact_top1"], "first_token_top1": r["first_token_top1"],
                "nll": r["nll"], "n_tokens": r["n_tokens"],
                "nll_per_token": r["nll_per_token"], "pred_id": r["pred_id"],
                "gold": t.get("answer_text"),
            }
            if fam == "paraphrase":
                row["variant"] = t.get("variant")
            rows.append(row)
    elif fam == "cloze_mc":
        for t in tasks:
            pid = gs.encode(t["prompt"])
            cids = [gs.encode(c) for c in t["candidates"]]
            ans = int(t["answer"])
            cand, best = scorer.score_candidates(pid, cids)
            rows.append({
                "id": t["id"], "book": t["book"], "item_id": t.get("item_id"),
                "correct": int(best == ans), "nll": cand[ans]["nll"],
                "n_tokens": cand[ans]["n"], "nll_per_token": cand[ans]["nll_per_token"],
                "pred_id": best, "pred": t["candidates"][best].strip(),
                "gold": t["candidates"][ans].strip(),
                "choice_nll_per_token": [round(c["nll_per_token"], 5) for c in cand],
            })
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
                logits = scorer._logits(win[:-1])
                logp = torch.log_softmax(logits, dim=-1)
                tgt = win[1:]
                nll_sum += float(-sum(float(logp[i, x]) for i, x in enumerate(tgt)))
                am = logits.argmax(-1).tolist()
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


def eval_cmd(args):
    cond = args.condition
    ART.mkdir(parents=True, exist_ok=True)
    EVALS.mkdir(parents=True, exist_ok=True)
    tasks, _tmeta, sha_before = load_v1_tasks()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _info = load_merged_base(device, train=False)
    guard_info = None
    ckpt_sha = None
    if cond in CONDITIONS:
        gp = GUARDS / f"guard_{cond}.json"
        if not gp.exists():
            raise RuntimeError(f"missing {gp}; run `guard --condition {cond}` first")
        guard_info = json.loads(gp.read_text(encoding="utf-8"))
        if not guard_info.get("accepted", False):
            raise RuntimeError(f"{cond} was rolled back by the retention guard; not evaluated")
        ckpt_path = ART / cond / "ckpt.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not ck["state"].get("completed", False):
            raise RuntimeError(f"{cond} checkpoint not completed")
        model.load_state_dict(ck["model"])
        ckpt_sha = sha_or_none(ckpt_path)
        if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
            raise RuntimeError("tied weights broken after load_state_dict")
    elif cond != "base":
        raise ValueError(cond)
    model.eval()
    scorer = ModelScorer(model, device)
    fam_rows = {}
    t0 = time.time()
    for fam in FAMILIES:
        ts = [t for t in tasks if t["family"] == fam]
        fam_rows[fam] = eval_family(scorer, ts, fam)
        if fam in ("cloze_open", "paraphrase"):
            k = sum(int(r["correct"]) for r in fam_rows[fam])
            kf = sum(int(r["first_token_top1"]) for r in fam_rows[fam])
            print(f"[dsp-eval] {cond} {fam}: n={len(fam_rows[fam])} span={k} first={kf} "
                  f"({time.time() - t0:.1f}s)", flush=True)
        elif fam == "cloze_mc":
            k = sum(int(r["correct"]) for r in fam_rows[fam])
            print(f"[dsp-eval] {cond} {fam}: n={len(fam_rows[fam])} acc={k}/{len(fam_rows[fam])}",
                  flush=True)
        else:
            nll = sum(r["nll"] for r in fam_rows[fam])
            nb = sum(r["n_bytes"] for r in fam_rows[fam])
            print(f"[dsp-eval] {cond} lm_block: bpb={nll / max(nb, 1) / math.log(2):.4f}",
                  flush=True)
    sha_after = verify_frozen()
    payload = {
        "schema": "data_supervision_eval_v1",
        "created_utc": now_utc(),
        "condition": cond,
        "frozen_tasks_sha256_before": sha_before,
        "frozen_tasks_sha256_after": sha_after,
        "frozen_tasks_ok": bool(sha_before == SUITE_SHA_EXPECTED == sha_after),
        "guard": guard_info,
        "families": fam_rows,
        "elapsed_seconds": round(time.time() - t0, 1),
        "provenance": {
            "checkpoint_sha256": sha_or_none(CKPT),
            "sleep_lora_sha256": sha_or_none(LORA),
            "condition_ckpt_sha256": ckpt_sha,
            "tokenizer_sha256": sha_or_none(TOK_PATH),
            "val_bin_sha256": sha_or_none(VAL_BIN),
            "tasks_meta_sha256": sha_or_none(TASKS_META_PATH),
        },
    }
    path = EVALS / f"eval_{cond}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[dsp-eval] wrote {path} elapsed={payload['elapsed_seconds']}s", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


# ---------------------------------------------------------------------- stats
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
    return out


def summarize_lm_block(rows):
    nll = sum(r["nll"] for r in rows)
    ntok = sum(r["n_tokens"] for r in rows)
    nbytes = sum(r["n_bytes"] for r in rows)
    ktop = sum(r["top1_k"] for r in rows)
    per_book = {}
    for b in sorted({r["book"] for r in rows}):
        rs = [r for r in rows if r["book"] == b]
        per_book[b] = {
            "bpb": round(sum(r["nll"] for r in rs) / max(sum(r["n_bytes"] for r in rs), 1) / math.log(2), 4),
            "top1": round(sum(r["top1_k"] for r in rs) / max(sum(r["n_tokens"] for r in rs), 1), 4),
        }
    return {"n_blocks": len(rows), "n_tokens": int(ntok), "n_bytes": int(nbytes),
            "bpb": round(nll / max(nbytes, 1) / math.log(2), 4),
            "nll_per_token": round(nll / max(ntok, 1), 4),
            "top1": round(ktop / max(ntok, 1), 4), "top1_wilson": gs.wilson(ktop, ntok),
            "per_book": per_book}


def book_boot_paired(rows_a, rows_b, field="correct", n_boot=2000, seed=1234):
    b_by_id = {r["id"]: r for r in rows_b}
    books = sorted({r["book"] for r in rows_a})
    by_book = {b: [] for b in books}
    for r in rows_a:
        br = b_by_id.get(r["id"])
        if br is None or r.get(field) is None or br.get(field) is None:
            continue
        by_book[r["book"]].append((r, br))
    rng = random.Random(seed)
    diffs = []
    for _ in range(int(n_boot)):
        sample = [rng.choice(books) for _ in books]
        vals = []
        for b in sample:
            for ra, rb in by_book.get(b, []):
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
    len_groups = {"1": [], "2-3": []}
    for r in rows:
        key = "1" if int(r["n_tokens"]) == 1 else "2-3"
        len_groups[key].append(r)
    out["answer_length"] = {}
    for k, rs in len_groups.items():
        if not rs:
            continue
        out["answer_length"][k] = {
            "n": len(rs),
            "acc": round(float(np.mean([r["correct"] for r in rs])), 4),
            "mean_nll_per_token": round(float(np.mean([r["nll_per_token"] for r in rs])), 4),
            "base_acc": round(float(np.mean([by_id[r["id"]]["correct"] for r in rs if r["id"] in by_id] or [0])), 4),
            "base_nll": round(float(np.mean([by_id[r["id"]]["nll_per_token"] for r in rs if r["id"] in by_id] or [0])), 4),
        }
    if all("_gold_freq" in r for r in rows) and token_freq is not None:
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


def arm_bar(cond, controls, conds, fam_summary, content_checks, guards):
    if cond not in conds:
        reason = "not_evaluated"
        if cond in guards and guards[cond].get("rolled_back"):
            reason = "rolled_back_retention_failed"
        return {"evaluated": False, "reason": reason, "verdict": "not_evaluated"}
    if "cloze_open" not in conds[cond]:
        return {"evaluated": False, "reason": "missing_cloze_open", "verdict": "not_evaluated"}
    mo = fam_summary["cloze_open"][cond]
    acc_ci = mo["vs_base"]["acc_diff"]["ci"]
    nll_ci = mo["vs_base"]["nll_diff"]["ci"]
    g = guards.get(cond, {})
    bar = {
        "open_top1_ci_excl_0": bool(acc_ci[0] > 0),
        "open_nll_ci_excl_0": bool(nll_ci[1] < 0),
        "retention_ok": bool(g.get("accepted", False)),
        "retention_delta_val_nll": g.get("delta_val_nll"),
    }
    for ctrl in controls:
        cc = content_checks.get("cloze_open", {}).get(ctrl)
        bar[f"nll_better_than_{ctrl}"] = bool(cc is not None and cc["nll_diff"]["ci"][1] < 0)
    bar["all"] = all(bool(v) for k, v in bar.items() if isinstance(v, bool))
    verdict = "positive_cleared_bar" if bar["all"] else "honest_negative_not_cleared"
    return {"evaluated": True, "controls": list(controls), "bar": bar, "verdict": verdict}


def summarize_cmd(args):
    ART.mkdir(parents=True, exist_ok=True)
    tasks, _meta, sha_tasks = load_v1_tasks()
    sha_after = verify_frozen()
    conds = {}
    eval_prov = {}
    for p in sorted(EVALS.glob("eval_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        cond = d["condition"]
        if not d.get("frozen_tasks_ok", False):
            raise RuntimeError(f"eval {p} has bad frozen tasks sha")
        conds[cond] = d["families"]
        eval_prov[cond] = {"provenance": d.get("provenance"), "guard": d.get("guard"),
                           "elapsed_seconds": d.get("elapsed_seconds"),
                           "frozen_tasks_sha256_after": d.get("frozen_tasks_sha256_after")}
    if "base" not in conds:
        raise RuntimeError("missing base eval")
    guards = {}
    for p in sorted(GUARDS.glob("guard_*.json")):
        gd = json.loads(p.read_text(encoding="utf-8"))
        guards[gd["condition"]] = gd
    base_val = json.loads(BASE_VAL_PATH.read_text(encoding="utf-8")) if BASE_VAL_PATH.exists() else {}
    # gold token frequencies from the 12M-token train.bin sample (as in meta_learning_pilot)
    train_mm = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    token_freq = np.bincount(np.asarray(train_mm[:TOKEN_FREQ_N]).astype(np.int64), minlength=VOCAB)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(TOK_PATH))
    for cond in conds:
        for r in conds[cond].get("cloze_open", []):
            ans_text = r.get("gold") or ""
            ids = tok.encode(" " + ans_text.strip(), add_special_tokens=False).ids if ans_text else []
            r["_gold_freq"] = int(token_freq[ids[0]]) if ids else 0
    fam_summary = {}
    content_checks = {}
    for fam in FAMILIES:
        if fam not in conds["base"]:
            continue
        fam_summary[fam] = {}
        for cond in ["base"] + list(CONDITIONS):
            if cond not in conds or fam not in conds[cond]:
                continue
            rows = conds[cond][fam]
            if fam == "lm_block":
                s = summarize_lm_block(rows)
                if cond != "base":
                    b_by_id = {r["id"]: r for r in conds["base"][fam]}
                    db = [r["bpb"] - b_by_id[r["id"]]["bpb"] for r in rows if r["id"] in b_by_id]
                    dt = [r["top1"] - b_by_id[r["id"]]["top1"] for r in rows if r["id"] in b_by_id]
                    s["bpb_delta_vs_base"] = round(float(np.mean(db)), 5) if db else None
                    s["top1_delta_vs_base"] = round(float(np.mean(dt)), 5) if dt else None
                fam_summary[fam][cond] = s
            else:
                s = summarize_family_rows(rows, fam)
                if cond != "base":
                    s["vs_base"] = compare_family(rows, conds["base"][fam], fam)
                    if fam == "cloze_open":
                        s["strata"] = strata_open(rows, conds["base"][fam], token_freq)
                fam_summary[fam][cond] = s
    # content specificity checks
    for primary, ctrls in (("ft_mtp", ("ft_ntp", "ft_ntp_short")),
                           ("ft_distill", ("ft_ntp", "ft_distill_shuffled", "ft_distill_blank"))):
        if primary not in conds:
            continue
        content_checks[primary] = {}
        for fam in FAMILIES:
            if fam not in conds[primary] or fam == "lm_block":
                continue
            content_checks[primary][fam] = {}
            for ctrl in ctrls:
                if ctrl in conds and fam in conds[ctrl]:
                    content_checks[primary][fam][ctrl] = compare_family(
                        conds[primary][fam], conds[ctrl][fam], fam)
    arm_a = arm_bar("ft_mtp", ("ft_ntp", "ft_ntp_short"), conds, fam_summary, content_checks.get("ft_mtp", {}), guards)
    arm_b = arm_bar("ft_distill", ("ft_ntp", "ft_distill_shuffled", "ft_distill_blank"),
                    conds, fam_summary, content_checks.get("ft_distill", {}), guards)
    # base reproduction vs published reference
    base_check = {}
    if "cloze_open" in fam_summary and "base" in fam_summary["cloze_open"]:
        bo = fam_summary["cloze_open"]["base"]
        base_check["cloze_open"] = {"correct": bo["correct"], "n": bo["n"],
                                    "mean_nll_per_token": bo["mean_nll_per_token"],
                                    "reference": BASE_REFERENCE["cloze_open"],
                                    "ok": bool(bo["correct"] == 4 and abs(bo["mean_nll_per_token"] - 6.4178) <= 0.01)}
    if "cloze_mc" in fam_summary and "base" in fam_summary["cloze_mc"]:
        bm = fam_summary["cloze_mc"]["base"]
        base_check["cloze_mc"] = {"correct": bm["correct"], "n": bm["n"],
                                  "reference": BASE_REFERENCE["cloze_mc"],
                                  "ok": bool(bm["correct"] == 104)}
    if "paraphrase" in fam_summary and "base" in fam_summary["paraphrase"]:
        bp = fam_summary["paraphrase"]["base"]
        base_check["paraphrase"] = {"correct": bp["correct"], "n": bp["n"],
                                    "mean_nll_per_token": bp["mean_nll_per_token"],
                                    "reference": BASE_REFERENCE["paraphrase"],
                                    "ok": bool(bp["correct"] == 0 and abs(bp["mean_nll_per_token"] - 11.5577) <= 0.02)}
    if "lm_block" in fam_summary and "base" in fam_summary["lm_block"]:
        bl = fam_summary["lm_block"]["base"]
        base_check["lm_block"] = {"bpb": bl["bpb"], "top1": bl["top1"],
                                  "reference": BASE_REFERENCE["lm_block"],
                                  "ok": bool(abs(bl["bpb"] - 1.3507) <= 0.005 and abs(bl["top1"] - 0.3295) <= 0.003)}
    # training / guard / leakage / teacher metadata
    training = {}
    for cond in CONDITIONS:
        tp = ART / cond / "train.json"
        if tp.exists():
            td = json.loads(tp.read_text(encoding="utf-8"))
            training[cond] = {k: td.get(k) for k in (
                "completed", "step", "target_steps", "tokens_seen", "tokens_target",
                "train_seconds", "tok_per_s", "n_backbone_params", "n_added_params",
                "lr", "warmup", "batch", "ctx", "seed", "anchor", "mtp_alpha",
                "distill_beta", "timing", "ckpt_sha256")}
            training[cond]["last_history"] = (td.get("history") or [])[-1:]
    leak = json.loads(LEAKAGE_PATH.read_text(encoding="utf-8")) if LEAKAGE_PATH.exists() else {}
    timing = json.loads(TIMING_PATH.read_text(encoding="utf-8")) if TIMING_PATH.exists() else {}
    win = json.loads(WINDOWS_PATH.read_text(encoding="utf-8")) if WINDOWS_PATH.exists() else {}
    win_meta = {k: win.get(k) for k in ("seed", "batch", "ctx", "steps", "n_windows",
                                        "n_token_positions", "n_books_used",
                                        "n_rejected_frozen_shingle_windows",
                                        "shingle_k_rejection",
                                        "book_id_overlap_corpus_vs_v1_v2", "boundaries_sha256")}
    tstats_path = TEACHER_CACHE / "_stats.json"
    tstats = json.loads(tstats_path.read_text(encoding="utf-8")) if tstats_path.exists() else {}
    tstats_out = {k: tstats.get(k) for k in ("windows", "windows_skipped", "student_positions",
                                             "aligned_positions", "kept_positions", "mass_sum",
                                             "completed_steps", "topk", "mass_threshold")}
    if tstats_out.get("kept_positions"):
        tstats_out["mean_matched_mass"] = round(tstats_out["mass_sum"] / tstats_out["kept_positions"], 4)
        tstats_out["aligned_rate"] = round(tstats_out["aligned_positions"] / max(tstats_out["student_positions"], 1), 4)
        tstats_out["kept_rate_of_student_positions"] = round(tstats_out["kept_positions"] / max(tstats_out["student_positions"], 1), 4)
    cleared = bool(arm_a.get("verdict") == "positive_cleared_bar" or arm_b.get("verdict") == "positive_cleared_bar")
    results = {
        "schema": "data_supervision_pilots_results_v1",
        "created_utc": now_utc(),
        "card": "t_a61c83cc",
        "protocol": "data_supervision_pilots_protocol.md",
        "frozen_tasks_sha256": sha_tasks,
        "frozen_tasks_sha256_after": sha_after,
        "frozen_tasks_ok": bool(sha_tasks == SUITE_SHA_EXPECTED == sha_after),
        "verdict": {
            "arm_a_mtp": arm_a["verdict"],
            "arm_b_distill": arm_b["verdict"],
            "any_bar_cleared": cleared,
        },
        "arms": {"arm_a": arm_a, "arm_b": arm_b},
        "base_reference": BASE_REFERENCE,
        "base_reproduction": base_check,
        "conditions_evaluated": sorted([c for c in conds.keys() if c != "base"]),
        "training": training,
        "guards": guards,
        "base_val": base_val,
        "families": fam_summary,
        "content_specificity": content_checks,
        "windows": win_meta,
        "leakage": leak,
        "teacher": TEACHER_META,
        "teacher_cache": tstats_out,
        "timing": timing,
        "eval_provenance": eval_prov,
        "audit": {
            "checkpoint_sha256": sha_or_none(CKPT),
            "sleep_lora_sha256": sha_or_none(LORA),
            "val_bin_sha256": sha_or_none(VAL_BIN),
            "tokenizer_sha256": sha_or_none(TOK_PATH),
            "val_bin_unchanged_retention_eval": True,
        },
        "notes": {
            "suite_v2": ("not evaluated; blind replication ruler; no v1 bar cleared" if not cleared
                         else "v1 bar cleared -> untuned v2 replication evaluation pending/required"),
            "b_i": "teacher-generated instruction/QA augmentation NOT implemented by pre-registered scope decision (raw-prose cloze primary; template-leakage risk; distillation tests supervision per token directly)",
            "scope_c": "no additional external text used",
            "retention": "guarded full fine-tune: val.bin ΔNLL <= +0.02 required; rollback on failure; replay = NTP CE on 100% train windows + L2-SP anchor 1e-3",
            "leakage_filter": "windows containing any 16-token shingle occurring in a frozen v1/v2 book rejected at sampling and redrawn (4 rejected); final shingle overlap 0/3,856,000",
            "rolled_back_controls": "ft_distill_shuffled (Δval NLL +0.2654) and ft_distill_blank (+0.0692) exceeded the +0.02 retention guard in this LR/budget and were rolled back per protocol; they were not evaluated on v1, so content-specific comparisons vs those two controls are unavailable",
            "v2_blind": "v2 tasks/targets never read during development",
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=1), encoding="utf-8")
    write_results_md(results)
    print(f"[dsp-sum] verdict A={arm_a['verdict']} B={arm_b['verdict']} wrote {OUT_JSON} {OUT_MD}",
          flush=True)
    for fam in FAMILIES:
        if fam not in fam_summary:
            continue
        print(f"[dsp-sum] family={fam}", flush=True)
        for cond, s in fam_summary[fam].items():
            if fam == "lm_block":
                print(f"   {cond:20s} bpb={s['bpb']} top1={s['top1']}"
                      + (f" d_bpb={s.get('bpb_delta_vs_base')}" if cond != "base" else ""), flush=True)
            else:
                vb = s.get("vs_base")
                print(f"   {cond:20s} n={s['n']} acc={s['acc']} nll/tok={s['mean_nll_per_token']}"
                      + (f" acc_ci={vb['acc_diff']['ci']} nll_ci={vb['nll_diff']['ci']} p={vb['mcnemar']['mcnemar_p']}" if vb else ""),
                      flush=True)
    return results


def write_results_md(res):
    L = []
    L.append("# Data/supervision ceiling pilots — multi-token heads + GPT-2 distillation (t_a61c83cc)\n")
    L.append(f"- Created: {res['created_utc']}")
    L.append(f"- Protocol: `{res['protocol']}`")
    L.append(f"- Frozen suite v1 sha256: `{res['frozen_tasks_sha256']}` (verified before/after: {res['frozen_tasks_ok']})")
    L.append(f"- Verdicts: **Arm A (MTP): {res['verdict']['arm_a_mtp']}**; "
             f"**Arm B (distill): {res['verdict']['arm_b_distill']}**; any bar cleared: {res['verdict']['any_bar_cleared']}")
    L.append(f"- Suite v2: {res['notes']['suite_v2']}")
    L.append(f"- Scope: {res['notes']['b_i']}")
    L.append(f"- Retention: {res['notes']['retention']}\n")
    if res.get("base_reproduction"):
        L.append("## Base reproduction (merged base = best.pt + sleep_lora.pt)\n")
        L.append("```json")
        L.append(json.dumps(res["base_reproduction"], indent=1))
        L.append("```\n")
    if res.get("training"):
        L.append("## Training (train-only 1,000×16 window stream, retention-guarded fine-tune)\n")
        L.append("| condition | steps | tokens | seconds | tok/s | added params | lr | status |")
        L.append("|---|---|---|---|---|---|---|---|")
        for c, t in res["training"].items():
            L.append(f"| {c} | {t.get('step')}/{t.get('target_steps')} | {t.get('tokens_seen')} | "
                     f"{t.get('train_seconds')} | {t.get('tok_per_s')} | {t.get('n_added_params')} | "
                     f"{t.get('lr')} | {'completed' if t.get('completed') else 'partial'} |")
        L.append("")
        if res.get("timing"):
            tm = res["timing"]
            L.append(f"- Probe step times: NTP {tm['ntp']['mean_step_s']} s, MTP {tm['mtp']['mean_step_s']} s "
                     f"(slowdown {tm['mtp_slowdown']}×); equal-wall-clock control `ft_ntp_short` = "
                     f"{tm['steps_short']} steps ({tm['tokens']['ntp_short']} tokens).\n")
    if res.get("guards"):
        L.append("## Retention guard (exact trainer val grid, 1,474,560 tokens)\n")
        L.append(f"- base val NLL: {res.get('base_val', {}).get('val_nll')}")
        L.append("| condition | val NLL | ΔNLL vs base | accepted |")
        L.append("|---|---|---|---|")
        for c, g in res["guards"].items():
            if c == "base":
                continue
            L.append(f"| {c} | {g.get('val_nll')} | {g.get('delta_val_nll')} | {g.get('accepted')} |")
        L.append("")
    if res.get("leakage"):
        lk = res["leakage"]
        L.append("## Data hygiene / leakage\n")
        L.append(f"- book-id overlap corpus_v2 vs v1/v2: `{lk.get('book_id_overlap_corpus_vs_v1_v2')}`")
        L.append(f"- 16-token shingle overlap of all {lk.get('windows_checked')} training windows vs v1+v2 books: "
                 f"**{lk.get('window_windows_matched')}/{lk.get('window_windows_total')} = {lk.get('window_match_rate')}** "
                 f"(windows with any match: {lk.get('windows_with_any_match')}; "
                 f"{res.get('windows', {}).get('n_rejected_frozen_shingle_windows')} contaminated windows rejected and redrawn at sampling)")
        L.append(f"- teacher-target alignment coverage: aligned {res.get('teacher_cache', {}).get('aligned_rate')}, "
                 f"kept {res.get('teacher_cache', {}).get('kept_rate_of_student_positions')} of positions; "
                 f"mean matched top-32 mass {res.get('teacher_cache', {}).get('mean_matched_mass')}\n")
    L.append("## Pre-registered bars\n")
    for arm, a in res["arms"].items():
        L.append(f"### {arm} ({a.get('verdict')})")
        if not a.get("evaluated"):
            L.append(f"- not evaluated: {a.get('reason')}\n")
            continue
        for k, v in a.get("bar", {}).items():
            L.append(f"- {k}: {v}")
        L.append("")
    L.append("## Frozen suite v1 — per family / condition\n")
    for fam in FAMILIES:
        fams = res["families"].get(fam)
        if not fams:
            continue
        L.append(f"### {fam}\n")
        if fam == "lm_block":
            L.append("| condition | bpb | nll/tok | top1 | Δbpb vs base |")
            L.append("|---|---|---|---|---|")
            for cond, s in fams.items():
                L.append(f"| {cond} | {s['bpb']} | {s['nll_per_token']} | {s['top1']} | "
                         f"{s.get('bpb_delta_vs_base', '-')} |")
            L.append("")
            continue
        L.append("| condition | n | acc | Wilson | nll/tok | vs base acc CI | vs base nll CI | McNemar p |")
        L.append("|---|---|---|---|---|---|---|---|")
        for cond, s in fams.items():
            vb = s.get("vs_base")
            L.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                cond, s["n"], s["acc"], s["wilson"], s["mean_nll_per_token"],
                vb["acc_diff"]["ci"] if vb else "-", vb["nll_diff"]["ci"] if vb else "-",
                vb["mcnemar"]["mcnemar_p"] if vb else "-"))
        L.append("")
    if res.get("content_specificity"):
        L.append("## Content/supervision specificity (primary vs controls, cloze_open)\n")
        L.append("| primary | control | acc diff CI | nll diff CI | McNemar p |")
        L.append("|---|---|---|---|---|")
        for prim, d in res["content_specificity"].items():
            for ctrl, c in d.get("cloze_open", {}).items():
                L.append(f"| {prim} | {ctrl} | {c['acc_diff']['ci']} | {c['nll_diff']['ci']} | {c['mcnemar']['mcnemar_p']} |")
        L.append("")
    for prim in ("ft_mtp", "ft_distill"):
        s = res["families"].get("cloze_open", {}).get(prim)
        if s and "strata" in s:
            L.append(f"## cloze_open strata ({prim})\n")
            L.append("```json")
            L.append(json.dumps(s["strata"], indent=1))
            L.append("```\n")
    if res.get("teacher"):
        L.append("## Teacher provenance\n")
        L.append("```json")
        L.append(json.dumps(res["teacher"], indent=1))
        L.append("```\n")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Data/supervision ceiling pilots (card t_a61c83cc)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("windows")
    sub.add_parser("leakage")
    sub.add_parser("probe-timing")
    p = sub.add_parser("cache-teacher")
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--end-step", type=int, default=STEPS)
    p.add_argument("--max-seconds", type=float, default=140.0)
    p = sub.add_parser("train")
    p.add_argument("--condition", choices=list(CONDITIONS), required=True)
    p.add_argument("--max-seconds", type=float, default=150.0)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("guard")
    p.add_argument("--condition", choices=["base"] + list(CONDITIONS), required=True)
    p = sub.add_parser("eval")
    p.add_argument("--condition", choices=["base"] + list(CONDITIONS), required=True)
    sub.add_parser("summarize")
    args = ap.parse_args()
    if args.cmd == "windows":
        windows_cmd(args)
    elif args.cmd == "leakage":
        leakage_cmd(args)
    elif args.cmd == "probe-timing":
        probe_timing_cmd(args)
    elif args.cmd == "cache-teacher":
        cache_teacher_cmd(args)
    elif args.cmd == "train":
        train_cmd(args)
    elif args.cmd == "guard":
        guard_cmd(args)
    elif args.cmd == "eval":
        eval_cmd(args)
    elif args.cmd == "summarize":
        summarize_cmd(args)
    else:
        raise ValueError(args.cmd)


if __name__ == "__main__":
    main()
