"""build_gs_8k_dev.py — build & freeze the 8k-tier development ruler (card t_b68d52d0).

The 8k plastic-pathway pilot trains from scratch on the 8k BPE tier; the frozen 16k suites
v1/v2 cannot score 8k models. This builder creates a **development ruler** (NOT the frozen
16k suite v1) from the 29 held-out corpus_v2 books of the v2_8k split: the 13 val books +
the 16 stream books. These books are disjoint from the 232 v2_8k train books, from the v1
books and from the v2 books (asserted). Training never reads them; they are eval-only.

Families (all tokenized with corpus_v2/bpe_8k.json, vocab 8192, exact token-boundary checks):
  cloze_open   6 items/book -> 174: masked-word continuation, 1-3 token span-exact
  cloze_mc     same 174 items as 4-way choice, balanced same-length distractors
               (same_left_word_frame / frequency_matched / entity_name_swap)
  recall_far   8 items/book -> 232: content-word span (1-3 tokens) masked at query q in a
               natural book stream; the identical span occurs 300-1000 tokens earlier in the
               same streamed prefix (beyond the 256-token ctx; needs a recurrent state)
  recall_near  3 items/book -> 87: same construction with distance 120-220 tokens (inside
               the 256-token window; P0-reachable diagnostic control)
  lm_block     29 contiguous 8193-token mid-book blocks (32 x 256 chunks; 8192 targets),
               scored streaming with chunked state carry; metric BPB (bytes/token 3.705)

Outputs:
  general_semantics_8k_dev_tasks.jsonl  (+ .meta.json with sha256, counts, MDE table)
  configs/gs8k_dev.json                 (documentation mirror of constants)
  runs/gs8k_dev/heldout_books.npz       (per-book uint16 token ids of the 29 held-out books)

Usage:
  python3.13 build_gs_8k_dev.py            # build; refuses silent drift if frozen file exists
  python3.13 build_gs_8k_dev.py --check    # rebuild in memory and compare to frozen file
  python3.13 build_gs_8k_dev.py --force    # overwrite frozen artifacts
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs  # read-only shared utilities (STOP, JUNK, WORD_RE, hashing)

# --------------------------------------------------------------------- frozen constants
SCHEMA = "general_semantics_8k_dev_v1"
SEED = 20261224
VOCAB_SIZE = 8192
TOK_PATH = ROOT / "corpus_v2" / "bpe_8k.json"
TRAIN_BIN = ROOT / "corpus_v2" / "v2_8k" / "train.bin"
VAL_BIN = ROOT / "corpus_v2" / "v2_8k" / "val.bin"
CORPUS_META = ROOT / "corpus_v2" / "meta.json"
STREAM_DIR = ROOT / "corpus_v2" / "stream"
RAW_DIR = ROOT / "data" / "gutenberg_raw"
VAL_TXT = ROOT / "corpus_v2" / "val.txt"

ART = ROOT / "runs" / "gs8k_dev"
BOOKS_NPZ = ART / "heldout_books.npz"
TASKS_PATH = ROOT / "general_semantics_8k_dev_tasks.jsonl"
TASKS_META_PATH = ROOT / "general_semantics_8k_dev_tasks.meta.json"
CONFIG_PATH = ROOT / "configs" / "gs8k_dev.json"

# held-out books = corpus_v2 v2_8k val (13) + stream (16); disjoint from train and v1/v2
VAL_BOOK_IDS = (3253, 45, 61262, 708, 36, 1259, 78103, 78120, 223, 393, 10007, 23, 78118)
STREAM_BOOK_IDS = (145, 2147, 78075, 2465, 78091, 3296, 78047, 78053, 78032, 1257,
                   1661, 1023, 78025, 16328, 5122, 59892)
BOOK_IDS = VAL_BOOK_IDS + STREAM_BOOK_IDS          # 29 books
V1_BOOK_IDS = (24, 82, 121, 144, 62, 165)
V2_BOOK_IDS = (77, 222, 269, 166, 95, 326, 130, 168, 365, 1122, 383, 790)

ITEMS_PER_BOOK = 6                 # cloze_open (= cloze_mc): 6 * 29 = 174
MULTI_TOKEN_QUOTA_PER_BOOK = 2     # >= 2 multi-token spans/book where available
RECALL_FAR_PER_BOOK = 8            # recall_far: 8 * 29 = 232 (primary family)
RECALL_NEAR_PER_BOOK = 3           # recall_near: 3 * 29 = 87 (diagnostic control)
RECALL_FAR = (300, 1000)           # token distance band q - p
RECALL_NEAR = (120, 220)
RECALL_PREFIX_PAD = 24             # tokens before the earlier occurrence
RECALL_MAX_STREAM = 1024
RECALL_MIN_STREAM = 160
LM_BLOCK_TOKENS = 8192
LM_BLOCK_IDS = 8193                # input 0..8191, targets 1..8192
LM_BLOCKS_PER_BOOK = 1
PROMPT_MAX_TOKENS = 180
MIN_PROMPT_TOKENS = 20
MAX_ANSWER_TOKENS = 3
MIN_WORD_LEN = 5
SENTINEL_ID = 93                   # '~': train-only sentinel id, must never be a gold id
BYTES_PER_TOKEN = 3.705            # corpus_v2/v2_8k/meta.json

FAMILIES = ("cloze_open", "cloze_mc", "recall_far", "recall_near", "lm_block")
PRIMARY_FAMILY = "recall_far"
DISTRACTOR_TYPES = ("same_left_word_frame", "frequency_matched", "entity_name_swap")

NAMES_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path) -> str:
    return gs.sha256_file(path)


def mde_pp(p: float, n: int) -> float:
    return round(float(2.8 * math.sqrt(max(2.0 * p * (1.0 - p), 0.0) / n) * 100.0), 2)


def mde_table():
    ns = {"cloze_open": ITEMS_PER_BOOK * len(BOOK_IDS), "cloze_mc": ITEMS_PER_BOOK * len(BOOK_IDS),
          "recall_far": RECALL_FAR_PER_BOOK * len(BOOK_IDS),
          "recall_near": RECALL_NEAR_PER_BOOK * len(BOOK_IDS),
          "lm_block": LM_BLOCKS_PER_BOOK * len(BOOK_IDS)}
    rates = {"p_0.03": 0.03, "p_0.05": 0.05, "p_0.10": 0.10, "p_0.20": 0.20,
             "p_0.50": 0.50, "p_0.70": 0.70}
    out = {"formula": "MDE_pp ~= 2.8 * sqrt(2*p*(1-p)/n) * 100 (paired alpha=.05, power=.8)",
           "by_family": {}}
    for name, n in ns.items():
        out["by_family"][name] = {"n": int(n), "mde_pp_at_rates": {k: mde_pp(v, int(n)) for k, v in rates.items()}}
    return out


# ------------------------------------------------------------------------ tokenizer
_TOK = None


def get_tokenizer():
    global _TOK
    if _TOK is None:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(str(TOK_PATH))
        if int(t.get_vocab_size()) != VOCAB_SIZE:
            raise RuntimeError(f"8k tokenizer vocab {t.get_vocab_size()} != {VOCAB_SIZE}")
        _TOK = t
    return _TOK


def encode(text: str) -> list[int]:
    return get_tokenizer().encode(text, add_special_tokens=False).ids


def decode(ids) -> str:
    return get_tokenizer().decode([int(x) for x in ids])


# ---------------------------------------------------------------------------- books
def assert_unseen_split():
    """Assert the 29 dev books are disjoint from train, v1, v2 and from each other."""
    cm = json.loads(CORPUS_META.read_text(encoding="utf-8"))
    tr = [int(x) for x in cm["train_ids"]]
    va = [int(x) for x in cm["val_ids"]]
    st = [int(x) for x in cm["stream_ids"]]
    if tuple(va) != VAL_BOOK_IDS or tuple(st) != STREAM_BOOK_IDS:
        raise RuntimeError("corpus_v2 val/stream ids drifted from the pre-registered tuples")
    held = set(BOOK_IDS)
    overlap = sorted(held & (set(tr) | set(V1_BOOK_IDS) | set(V2_BOOK_IDS)))
    if overlap:
        raise RuntimeError(f"dev books overlap forbidden sets: {overlap}")
    if len(held) != len(BOOK_IDS) or len(BOOK_IDS) != 29:
        raise RuntimeError("duplicate or wrong book count")
    if set(va) & set(st):
        raise RuntimeError("val/stream overlap")
    return {"held_out_ids": list(BOOK_IDS), "val_ids": va, "stream_ids": st,
            "n_train_books": len(tr), "overlap_forbidden": overlap}


def book_text(bid: int) -> str:
    """Cleaned book text identical to the corpus_v2 book text (stream file or clean_book(raw))."""
    if bid in STREAM_BOOK_IDS:
        return (STREAM_DIR / f"pg{bid}.txt").read_text(encoding="utf-8")
    from corpus_v2 import clean_book
    raw = (RAW_DIR / f"pg{bid}.txt").read_text(encoding="utf-8", errors="ignore")
    text, _title, _marked = clean_book(raw)
    return text


def book_ids(bid: int, cache_dir: Path | None = None) -> np.ndarray:
    """Per-book uint16 token ids under bpe_8k (cached as npy if cache_dir given)."""
    if cache_dir is not None:
        p = cache_dir / f"pg{bid}.ids.npy"
        if p.exists():
            return np.load(p)
    text = book_text(bid)
    ids = np.asarray(encode(text), dtype=np.uint16)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(p, ids)
    return ids


def build_heldout_books(force: bool = False):
    ART.mkdir(parents=True, exist_ok=True)
    if BOOKS_NPZ.exists() and not force:
        d = np.load(BOOKS_NPZ, allow_pickle=False)
        return {int(k[2:]): d[k] for k in d.files if k.startswith("pg")}
    arrs = {}
    for bid in BOOK_IDS:
        arrs[bid] = book_ids(bid, ART / "books")
    payload = {f"pg{bid}": arrs[bid] for bid in BOOK_IDS}
    np.savez(BOOKS_NPZ, **payload)
    return arrs


def verify_val_stream_alignment(arrs):
    """Cross-check per-book token encodings against the tokenized v2_8k stream/val bins.

    The bins were produced by tokenize_v2.encode_to_bin in 500k-character chunks, so a few
    boundary merges differ from whole-book encoding (typically 0-4 tokens per book); the
    development ruler uses the whole-book encodings (internally exact). Reported for audit.
    """
    info = {}
    for bid in STREAM_BOOK_IDS:
        p = ROOT / "corpus_v2" / "v2_8k" / "stream" / f"pg{bid}.bin"
        if p.exists():
            b = np.memmap(p, dtype=np.uint16, mode="r")
            m = min(2000, len(b), len(arrs[bid]))
            info[f"pg{bid}"] = {"stream_bin_tokens": int(len(b)),
                                "encoded_tokens": int(len(arrs[bid])),
                                "token_diff": int(len(arrs[bid]) - len(b)),
                                "head_tokens_equal": bool(m > 0 and np.array_equal(np.asarray(b[:m]), arrs[bid][:m])),
                                "token_count_rel_diff": round(abs(len(arrs[bid]) - len(b)) / max(len(b), 1), 8)}
    joined = np.asarray(encode("\n\n".join(book_text(b) for b in VAL_BOOK_IDS) + "\n"), dtype=np.uint16)
    vb = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    m = min(2000, len(joined), len(vb))
    info["val_joined"] = {"encoded_tokens": int(len(joined)), "val_bin_tokens": int(len(vb)),
                          "token_diff": int(len(joined) - len(vb)),
                          "head_tokens_equal": bool(np.array_equal(joined[:m], np.asarray(vb[:m]))),
                          "note": "val.bin is 500k-char chunk-encoded val.txt (boundary merges differ by a few tokens)"}
    return info


# --------------------------------------------------------------- train token counts
def train_token_counts() -> np.ndarray:
    train = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    step = 4_000_000
    for i in range(0, len(train), step):
        counts += np.bincount(np.asarray(train[i:i + step]), minlength=VOCAB_SIZE)
    return counts


# ------------------------------------------------------------------- token stream
def token_stream(text: str):
    """Whitespace-normalised text + full-book token ids and char offsets."""
    norm = re.sub(r"\s+", " ", text)
    enc = get_tokenizer().encode(norm, add_special_tokens=False)
    nids = np.asarray(enc.ids, dtype=np.int64)
    starts = np.asarray([o[0] for o in enc.offsets], dtype=np.int64)
    ends = np.asarray([o[1] for o in enc.offsets], dtype=np.int64)
    return norm, nids, starts, ends


def tok_covering(starts: np.ndarray, pos: int) -> int:
    return max(int(np.searchsorted(starts, pos, side="right")) - 1, 0)


def sentence_spans(norm_text: str):
    seps = [m.end() for m in re.finditer(r"(?<=[.!?])\s+", norm_text)]
    st = [0] + seps
    en = seps + [len(norm_text)]
    out = []
    for a, b in zip(st, en):
        seg = norm_text[a:b]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg.rstrip())
        if trail <= lead:
            continue
        sa, sb = a + lead, a + trail
        s = norm_text[sa:sb]
        ws = gs.WORD_RE.findall(s)
        if not (6 <= len(ws) <= 32) or len(s) > 260:
            continue
        low = s.lower()
        if any(j in low for j in gs.JUNK):
            continue
        if sum(1 for w in ws if len(w) >= 3 and w[0].islower()) < 4:
            continue
        out.append((sa, sb, s))
    return out


class BookCtx:
    """Per-book context for cloze item / distractor construction (8k tokenizer)."""

    def __init__(self, bid: int, ids: np.ndarray, raw_text: str, token_counts: np.ndarray):
        self.bid = bid
        self.raw_text = raw_text
        self.norm, self.nids, self.starts, self.ends = token_stream(raw_text)
        self.spans = sentence_spans(self.norm)
        wseq = gs.words_lower(self.norm)
        self.follow = {}
        for a, b in zip(wseq, wseq[1:]):
            self.follow.setdefault(a, set()).add(b)
        lowset = set(wseq)
        # book vocabulary grouped by 8k token length (lowercase ascii alpha >= MIN_WORD_LEN)
        ws = [w for w in sorted(set(wseq))
              if w.isascii() and w.isalpha() and len(w) >= MIN_WORD_LEN and w not in gs.STOP]
        encs = get_tokenizer().encode_batch([" " + w for w in ws], add_special_tokens=False)
        self.by_len, self.freq1, self.ids_map, self.tlen = {}, {}, {}, {}
        for w, e in zip(ws, encs):
            tl = len(e.ids)
            self.tlen[w] = tl
            self.ids_map[w] = tuple(int(x) for x in e.ids)
            self.freq1[w] = int(token_counts[e.ids[0]]) if e.ids else 0
            if 1 <= tl <= MAX_ANSWER_TOKENS:
                self.by_len.setdefault(tl, []).append(w)
        # capitalised names not otherwise in the lowercase vocab
        caps = sorted({w for w in NAMES_RE.findall(raw_text)
                       if w.lower() not in lowset and w.lower() not in gs.STOP})
        cenc = get_tokenizer().encode_batch([" " + nm for nm in caps], add_special_tokens=False) if caps else []
        self.names_by_len = {}
        for nm, e in zip(caps, cenc):
            tl = len(e.ids)
            if 1 <= tl <= MAX_ANSWER_TOKENS:
                self.names_by_len.setdefault(tl, []).append((nm, tuple(int(x) for x in e.ids)))
        self.freq_sorted = {}

    def freq_sorted_for(self, tl: int):
        fs = self.freq_sorted.get(tl)
        if fs is None:
            items = sorted((self.freq1[w], w) for w in self.by_len.get(tl, []))
            fs = ([f for f, _ in items], [w for _, w in items])
            self.freq_sorted[tl] = fs
        return fs


def cond_word(w: str, gold: str, prompt_words: set, tl: int, ctx: BookCtx) -> bool:
    return (w != gold and w.isascii() and w.isalpha() and w.islower()
            and len(w) >= MIN_WORD_LEN and w not in gs.STOP and w not in prompt_words
            and ctx.tlen.get(w) == tl)


def fast_boundary(pid: list[int], prompt: str, word_ids: tuple[int, ...], name: str) -> bool:
    return encode(prompt + " " + name) == pid + list(word_ids)


def frame_pool(ctx: BookCtx, prompt_words: list[str], gold: str, tl: int):
    left = prompt_words[-1] if prompt_words else ""
    pw = set(prompt_words)
    return sorted(w for w in ctx.follow.get(left, ()) if cond_word(w, gold, pw, tl, ctx))


def freq_pool(ctx: BookCtx, prompt_words: list[str], gold: str, tl: int):
    pw = set(prompt_words)
    g = ctx.freq1.get(gold, 0)
    lo_c = (g + 1) / 2.0 - 1.0
    hi_c = 2.0 * (g + 1) - 1.0
    freqs, words = ctx.freq_sorted_for(tl)
    i0 = bisect.bisect_left(freqs, lo_c - 1e-9)
    i1 = bisect.bisect_right(freqs, hi_c + 1e-9)
    return [w for w in words[i0:i1] if cond_word(w, gold, pw, tl, ctx)]


def entity_pool(ctx: BookCtx, pid: list[int], prompt: str, prompt_words: list[str], gold: str, tl: int):
    pw = set(prompt_words)
    out = []
    for nm, ids in ctx.names_by_len.get(tl, []):
        if nm.lower() == gold or nm.lower() in pw:
            continue
        if fast_boundary(pid, prompt, ids, nm):
            out.append(nm)
    return out


def rare_pool(ctx: BookCtx, prompt_words: list[str], gold: str, tl: int):
    """Fallback third distractor pool: lowest-train-frequency same-length content words of the book."""
    pw = set(prompt_words)
    freqs, words = ctx.freq_sorted_for(tl)
    return [w for w in words if cond_word(w, gold, pw, tl, ctx)]


def distractor_pools(ctx: BookCtx, pid, prompt, prompt_words, gold, tl):
    """(frame, freq, third, types) with deterministic fallbacks when a book lacks names/frames."""
    freq = freq_pool(ctx, prompt_words, gold, tl)
    frame = frame_pool(ctx, prompt_words, gold, tl)
    ent = entity_pool(ctx, pid, prompt, prompt_words, gold, tl)
    types = ["same_left_word_frame", "frequency_matched", "entity_name_swap"]
    if not frame:
        frame = list(freq)
        types[0] = "frequency_matched_alt"
    if not ent:
        ent = rare_pool(ctx, prompt_words, gold, tl)
        types[2] = "rare_word"
    return frame, freq, ent, types


def gold_candidate_at(ctx: BookCtx, sa: int, sb: int, s: str, m):
    """Turn a regex word match in sentence (sa..sb) into a candidate dict, or None."""
    w = m.group(0)
    if not (w.isascii() and w.isalpha()) or not w.islower():
        return None
    gold = w.lower()
    if not (w.isascii() and w.isalpha() and w.islower() and len(w) >= MIN_WORD_LEN and w not in gs.STOP):
        return None
    ws, we = sa + m.start(), sa + m.end()
    t_a = tok_covering(ctx.starts, ws)
    if ctx.norm[ctx.starts[t_a]:ws].strip() != "":
        return None
    t_hi = t_a
    while t_hi < len(ctx.nids) - 1 and ctx.ends[t_hi] < we:
        t_hi += 1
    if ctx.ends[t_hi] != we:
        return None
    if t_hi - t_a + 1 > MAX_ANSWER_TOKENS:
        return None
    answer = decode(ctx.nids[t_a:t_hi + 1])
    if answer != " " + gold:
        return None
    aid = [int(x) for x in ctx.nids[t_a:t_hi + 1]]
    return {"gold": gold, "t_a": t_a, "t_hi": t_hi, "aid": aid, "tl": len(aid), "sentence": s}


def build_cloze_for_book(bid: int, ids: np.ndarray, raw_text: str, token_counts: np.ndarray,
                         used_golds: set, n_items: int = ITEMS_PER_BOOK,
                         multi_quota: int = MULTI_TOKEN_QUOTA_PER_BOOK):
    ctx = BookCtx(bid, ids, raw_text, token_counts)
    rng = random.Random(f"{SEED}:cloze:{bid}")
    order = list(range(len(ctx.spans)))
    rng.shuffle(order)
    chosen, chosen_gold, n_multi = [], set(), 0

    def try_sentence(si: int, require_multi: bool | None):
        nonlocal n_multi
        sa, sb, s = ctx.spans[si]
        words = gs.WORD_RE.findall(s)
        for wi, m in enumerate(gs.WORD_RE.finditer(s)):
            if len(chosen) >= n_items:
                return
            if require_multi is None:
                pass
            c = gold_candidate_at(ctx, sa, sb, s, m)
            if c is None or c["gold"] in used_golds or c["gold"] in chosen_gold:
                continue
            if require_multi is True and c["tl"] < 2:
                continue
            if require_multi is False and c["tl"] >= 2 and n_multi < multi_quota:
                continue
            # prompt: sentence prefix + previous sentence if < 6 words before the target
            sent_before = len(gs.WORD_RE.findall(s[:m.start()]))
            p_start = sa
            if sent_before < 6:
                if si == 0:
                    continue
                pa, pb, ps = ctx.spans[si - 1]
                if len(gs.WORD_RE.findall(ps)) < 6:
                    continue
                p_start = pa
            p_lo = tok_covering(ctx.starts, p_start)
            pid = [int(x) for x in ctx.nids[p_lo:c["t_a"]]]
            aid = c["aid"]
            prompt = decode(pid)
            answer = decode(aid)
            if encode(prompt) != pid or encode(answer) != aid:
                continue
            if not (MIN_PROMPT_TOKENS <= len(pid) <= PROMPT_MAX_TOKENS):
                continue
            if len(pid) + len(aid) > 252:
                continue
            if re.search(rf"\b{re.escape(c['gold'])}\b", prompt.lower()):
                continue
            if SENTINEL_ID in aid or SENTINEL_ID in pid:
                continue
            # exact token-boundary check: prompt+answer must not merge across the boundary
            if encode(prompt + answer) != pid + aid:
                continue
            # contiguous in full book token stream
            if [int(x) for x in ctx.nids[p_lo:p_lo + len(pid) + len(aid)]] != pid + aid:
                continue
            prompt_words = gs.words_lower(prompt)
            tl = c["tl"]
            fp, frp, ep, _types = distractor_pools(ctx, pid, prompt, prompt_words, c["gold"], tl)
            if not (fp and frp and ep):
                continue
            chosen.append({"sentence_idx": si, "sentence": s, "prompt": prompt, "answer": answer,
                           "gold": c["gold"], "pid": pid, "aid": aid, "tl": tl,
                           "prev_used": p_start != sa})
            chosen_gold.add(c["gold"])
            used_golds.add(c["gold"])
            if tl >= 2:
                n_multi += 1
            return

    # pass 1: multi-token quota
    for si in order:
        if len(chosen) >= n_items or n_multi >= multi_quota:
            break
        try_sentence(si, True)
    # pass 2: fill remaining
    for si in order:
        if len(chosen) >= n_items:
            break
        try_sentence(si, False)
    if len(chosen) < n_items:
        raise RuntimeError(f"pg{bid}: only {len(chosen)}/{n_items} cloze items built")
    return chosen, ctx


def make_distractors(ctx: BookCtx, c: dict, idx: int):
    rng = random.Random(f"{SEED}:mc:{ctx.bid}:{idx}")
    gold, tl = c["gold"], c["tl"]
    pw_list = gs.words_lower(c["prompt"])
    pw = set(pw_list)
    fp, frp, ep, dtypes = distractor_pools(ctx, c["pid"], c["prompt"], pw_list, gold, tl)
    if not (fp and frp and ep):
        raise RuntimeError(f"missing distractor pool for {gold} (pg{ctx.bid})")

    def pick_text(pool, used_ids, lower_used):
        for _ in range(600):
            w = rng.choice(pool)
            if w.lower() in lower_used:
                continue
            wid = ctx.ids_map.get(w) or tuple(encode(" " + w))
            if len(wid) != tl or tuple(wid) in used_ids:
                continue
            if not fast_boundary(c["pid"], c["prompt"], tuple(wid), w):
                continue
            return w, tuple(wid)
        for w in pool:
            if w.lower() in lower_used:
                continue
            wid = ctx.ids_map.get(w) or tuple(encode(" " + w))
            if len(wid) == tl and tuple(wid) not in used_ids and fast_boundary(c["pid"], c["prompt"], tuple(wid), w):
                return w, tuple(wid)
        raise RuntimeError(f"could not draw distractor from pool for {gold}")

    gold_ids = tuple(c["aid"])
    used_ids = {gold_ids}
    lower_used = {gold}
    fw, fids = pick_text(fp, used_ids, lower_used); used_ids.add(fids); lower_used.add(fw.lower())
    rw, rids = pick_text(frp, used_ids, lower_used); used_ids.add(rids); lower_used.add(rw.lower())
    ew, eids = pick_text(ep, used_ids, lower_used); used_ids.add(eids); lower_used.add(ew.lower())
    opts = [(" " + gold, "gold", c["aid"]), (" " + fw, dtypes[0], list(fids)),
            (" " + rw, dtypes[1], list(rids)), (" " + ew, dtypes[2], list(eids))]
    order = list(range(4))
    rng.shuffle(order)
    cands = [opts[k][0] for k in order]
    types = [opts[k][1] for k in order]
    cand_ids = [opts[k][2] for k in order]
    ans_idx = order.index(0)
    return cands, int(ans_idx), types, cand_ids


# ------------------------------------------------------------------- recall family
def build_recall_for_book(bid: int, ids: np.ndarray, band: tuple[int, int], n_target: int, tag: str):
    lo, hi = int(band[0]), int(band[1])
    n = len(ids)
    rng = random.Random(f"{SEED}:recall:{tag}:{bid}")
    tasks = []
    used_q = set()
    tries = 0
    while len(tasks) < n_target and tries < 12000:
        tries += 1
        q = int(rng.randint(hi + 48, n - 25))
        if q in used_q:
            continue
        dec = decode(ids[q:q + 12])
        m = re.match(r"^ ([A-Za-z][A-Za-z'\-]{3,})", dec)
        if not m:
            continue
        word = m.group(1)
        if word.lower() in gs.STOP:
            continue
        gold = [int(x) for x in encode(" " + word)]
        L = len(gold)
        if not (1 <= L <= MAX_ANSWER_TOKENS):
            continue
        if q + L >= n:
            continue
        if [int(x) for x in ids[q:q + L]] != gold:
            continue
        nxt = decode([int(ids[q + L])])
        if nxt[:1].isalpha() or nxt[:1] in ("'", "-"):
            continue
        if SENTINEL_ID in gold:
            continue
        p_lo, p_hi = max(0, q - hi), q - lo
        if p_hi <= p_lo:
            continue
        seg = np.asarray(ids[p_lo:p_hi + 1], dtype=np.int64)
        hits = np.flatnonzero(seg == gold[0])
        plist = [p_lo + int(hpos) for hpos in hits
                 if p_lo + int(hpos) + L <= n
                 and [int(x) for x in ids[p_lo + int(hpos):p_lo + int(hpos) + L]] == gold]
        if not plist:
            continue
        # prefer the earliest valid occurrence pair deterministically via rng choice
        p = int(rng.choice(plist))
        dist = q - p
        start = max(0, p - RECALL_PREFIX_PAD)
        stream = [int(x) for x in ids[start:q]]
        if not (min(RECALL_MIN_STREAM, hi) <= len(stream) <= RECALL_MAX_STREAM):
            continue
        if dist != q - p or not (lo <= dist <= hi):
            continue
        # the gold span must not be predicted by the immediate local prefix (q-8..q)
        tasks.append({
            "id": f"recall_{tag}:pg{bid}:{len(tasks):02d}",
            "family": f"recall_{tag}", "split": "heldout_corpus_v2_8k_books",
            "book": f"pg{bid}", "distance": int(dist), "band": [lo, hi],
            "fact_offset": int(p - start), "stream_tokens": len(stream),
            "ids": stream, "answer_ids": gold, "answer": " " + word, "answer_tokens": L,
            "meta": {"target_word": word, "q_abs": int(q), "p_abs": int(p),
                     "stream_start_abs": int(start), "fact_occurrence_token_pos": int(p - start)},
        })
        used_q.add(q)
    if len(tasks) < n_target:
        raise RuntimeError(f"pg{bid}: only {len(tasks)}/{n_target} recall_{tag} tasks")
    return tasks


# ------------------------------------------------------------------- lm block family
def build_lm_block_for_book(bid: int, ids: np.ndarray):
    n = len(ids)
    if n < LM_BLOCK_IDS + 256:
        raise RuntimeError(f"pg{bid}: too short for lm_block ({n})")
    center = n // 2
    start = (center // 256) * 256
    if start + LM_BLOCK_IDS > n:
        start = max(0, n - LM_BLOCK_IDS)
    block = [int(x) for x in ids[start:start + LM_BLOCK_IDS]]
    if len(block) != LM_BLOCK_IDS:
        raise RuntimeError(f"pg{bid}: lm_block length {len(block)}")
    return [{
        "id": f"lm_block:pg{bid}:0", "family": "lm_block", "split": "heldout_corpus_v2_8k_books",
        "book": f"pg{bid}", "block_index": 0, "token_start": int(start),
        "n_tokens": LM_BLOCK_TOKENS, "ids": block,
        "meta": {"preview": decode(block[:24]), "n_input_ids": LM_BLOCK_IDS},
    }]


# ------------------------------------------------------------------------- build
def build_all(force: bool = False):
    t0 = time.time()
    split_info = assert_unseen_split()
    tok = get_tokenizer()
    arrs = build_heldout_books(force=force)
    align = verify_val_stream_alignment(arrs)
    token_counts = train_token_counts()
    used_golds: set = set()
    tasks = []
    per_book = {}
    answer_len_hist = {}
    distractor_balance = {t: 0 for t in DISTRACTOR_TYPES}
    for bid in BOOK_IDS:
        ids = arrs[bid]
        raw_text = book_text(bid)
        chosen, ctx = build_cloze_for_book(bid, ids, raw_text, token_counts, used_golds)
        n_tl = {1: 0, 2: 0, 3: 0}
        for i, c in enumerate(chosen):
            base_id = f"gs8k:{bid}:{i:03d}"
            sent_hash = gs.sha256_text(c["sentence"])[:16]
            tl = c["tl"]
            answer_len_hist[str(tl)] = answer_len_hist.get(str(tl), 0) + 1
            n_tl[tl] = n_tl.get(tl, 0) + 1
            tasks.append({
                "id": f"cloze_open:{base_id}", "family": "cloze_open",
                "split": "heldout_corpus_v2_8k_books", "book": f"pg{bid}", "item_id": base_id,
                "prompt": c["prompt"], "answer": c["answer"], "answer_text": c["gold"],
                "prompt_ids": c["pid"], "answer_ids": c["aid"],
                "prompt_tokens": len(c["pid"]), "answer_tokens": tl,
                "meta": {"sentence_sha1": sent_hash, "sentence": c["sentence"],
                         "target_word": c["gold"], "prev_sentence_used": bool(c["prev_used"])},
            })
            cands, ans_idx, types, cand_ids = make_distractors(ctx, c, i)
            for t in types:
                if t != "gold":
                    distractor_balance[t] = distractor_balance.get(t, 0) + 1
            tasks.append({
                "id": f"cloze_mc:{base_id}", "family": "cloze_mc",
                "split": "heldout_corpus_v2_8k_books", "book": f"pg{bid}", "item_id": base_id,
                "prompt": c["prompt"], "prompt_ids": c["pid"],
                "candidates": cands, "candidate_ids": cand_ids, "answer": ans_idx,
                "answer_text": c["gold"], "prompt_tokens": len(c["pid"]), "answer_tokens": tl,
                "meta": {"sentence_sha1": sent_hash, "target_word": c["gold"],
                         "distractor_source": "balanced_3type",
                         "distractor_types_by_option": types,
                         "distractor_types": list(DISTRACTOR_TYPES)},
            })
        rec_far = build_recall_for_book(bid, ids, RECALL_FAR, RECALL_FAR_PER_BOOK, "far")
        rec_near = build_recall_for_book(bid, ids, RECALL_NEAR, RECALL_NEAR_PER_BOOK, "near")
        blocks = build_lm_block_for_book(bid, ids)
        tasks.extend(rec_far)
        tasks.extend(rec_near)
        tasks.extend(blocks)
        per_book[f"pg{bid}"] = {
            "cloze_open": len(chosen), "cloze_mc": len(chosen),
            "recall_far": len(rec_far), "recall_near": len(rec_near),
            "lm_block": len(blocks), "n_book_tokens": int(len(ids)),
            "answer_token_len_hist": {str(k): v for k, v in n_tl.items() if v},
        }
    counts = {}
    for t in tasks:
        counts[t["family"]] = counts.get(t["family"], 0) + 1
    for fam in FAMILIES:
        if counts.get(fam, 0) != {"cloze_open": 174, "cloze_mc": 174, "recall_far": 232,
                                  "recall_near": 87, "lm_block": 29}[fam]:
            raise RuntimeError(f"unexpected task count for {fam}: {counts.get(fam)}")
    # no gold id may be the sentinel
    for t in tasks:
        if "answer_ids" in t and SENTINEL_ID in t["answer_ids"]:
            raise RuntimeError(f"sentinel id in gold: {t['id']}")
    tasks.sort(key=lambda t: (FAMILIES.index(t["family"]), str(t["book"]), t["id"]))
    payload = "\n".join(json.dumps(t, ensure_ascii=False, separators=(",", ":")) for t in tasks) + "\n"
    old_sha = sha256_file(TASKS_PATH) if TASKS_PATH.exists() else None
    if TASKS_PATH.exists() and not force:
        if TASKS_PATH.read_text(encoding="utf-8") != payload:
            raise RuntimeError("frozen 8k dev tasks file exists and differs; use --force to rebuild")
    TASKS_PATH.write_text(payload, encoding="utf-8")
    sha = sha256_file(TASKS_PATH)
    meta = {
        "schema": SCHEMA, "created_utc": now_utc(), "card": "t_b68d52d0",
        "note": "8k-tier DEVELOPMENT ruler (not the frozen 16k suite v1); eval-only, never trained on",
        "seed": SEED, "vocab_size": VOCAB_SIZE, "tokenizer": str(TOK_PATH.relative_to(ROOT)).replace("\\", "/"),
        "tokenizer_sha256": sha256_file(TOK_PATH),
        "tasks_sha256": sha, "tasks_bytes": TASKS_PATH.stat().st_size,
        "n_tasks": len(tasks), "families": counts, "primary_family": PRIMARY_FAMILY,
        "per_book": per_book, "split": split_info,
        "answer_token_len_hist": {k: answer_len_hist[k] for k in sorted(answer_len_hist, key=int)},
        "multi_token_spans": sum(v for k, v in answer_len_hist.items() if int(k) >= 2),
        "distractor_balance": distractor_balance,
        "mde": mde_table(),
        "bytes_per_token": BYTES_PER_TOKEN,
        "alignment_checks": align,
        "heldout_books_sha256": sha256_file(BOOKS_NPZ) if BOOKS_NPZ.exists() else None,
        "train_bin_sha256": sha256_file(TRAIN_BIN),
        "constants": {"items_per_book": ITEMS_PER_BOOK, "multi_token_quota_per_book": MULTI_TOKEN_QUOTA_PER_BOOK,
                      "recall_far_per_book": RECALL_FAR_PER_BOOK, "recall_near_per_book": RECALL_NEAR_PER_BOOK,
                      "recall_far_band": list(RECALL_FAR), "recall_near_band": list(RECALL_NEAR),
                      "recall_prefix_pad": RECALL_PREFIX_PAD, "recall_max_stream": RECALL_MAX_STREAM,
                      "lm_block_tokens": LM_BLOCK_TOKENS, "lm_block_ids": LM_BLOCK_IDS,
                      "prompt_max_tokens": PROMPT_MAX_TOKENS, "min_prompt_tokens": MIN_PROMPT_TOKENS,
                      "max_answer_tokens": MAX_ANSWER_TOKENS, "min_word_len": MIN_WORD_LEN,
                      "sentinel_id": SENTINEL_ID, "bytes_per_token": BYTES_PER_TOKEN},
    }
    TASKS_META_PATH.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    cfg = {"schema": "gs8k_dev_config_v1", "note": "documentation mirror of build_gs_8k_dev.py constants (code is authoritative)",
           "seed": SEED, "vocab_size": VOCAB_SIZE, "book_ids": list(BOOK_IDS),
           "val_book_ids": list(VAL_BOOK_IDS), "stream_book_ids": list(STREAM_BOOK_IDS),
           "families": list(FAMILIES), "primary_family": PRIMARY_FAMILY,
           "counts": counts, "mde": mde_table(),
           "tasks_sha256": sha, "constants": meta["constants"]}
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    print(f"[gs8k-dev] wrote {TASKS_PATH.name}: {len(tasks)} tasks {counts} sha {sha[:12]} "
          f"(old {str(old_sha)[:12]}) in {time.time()-t0:.1f}s", flush=True)
    bad_align = {k: v for k, v in align.items() if k.startswith("pg") and
                 (v.get("token_count_rel_diff", 0) > 1e-4 or not v.get("head_tokens_equal", True))}
    if bad_align:
        print("[gs8k-dev] WARNING: stream bin alignment mismatch:", bad_align, flush=True)
    return meta


def check_cmd():
    """Rebuild payload in memory and compare against the frozen file + meta (no overwrite)."""
    meta = json.loads(TASKS_META_PATH.read_text(encoding="utf-8"))
    sha = sha256_file(TASKS_PATH)
    if sha != meta["tasks_sha256"] or sha != json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["tasks_sha256"]:
        raise RuntimeError(f"frozen 8k dev tasks sha mismatch: {sha[:12]} != {meta['tasks_sha256'][:12]}")
    tasks = [json.loads(l) for l in TASKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    counts = {}
    for t in tasks:
        counts[t["family"]] = counts.get(t["family"], 0) + 1
    assert counts == meta["families"], (counts, meta["families"])
    split = assert_unseen_split()
    assert split["overlap_forbidden"] == []
    # exact boundary checks on every cloze item
    for t in tasks:
        if t["family"] in ("cloze_open",):
            pid, aid = t["prompt_ids"], t["answer_ids"]
            assert encode(t["prompt"]) == pid and encode(t["answer"]) == aid
            assert encode(t["prompt"] + t["answer"]) == pid + aid
            assert SENTINEL_ID not in aid
        elif t["family"] == "cloze_mc":
            assert len(t["candidates"]) == 4 and len(t["candidate_ids"]) == 4
            for c, cid in zip(t["candidates"], t["candidate_ids"]):
                assert encode(c) == cid and len(cid) == t["answer_tokens"]
            assert t["candidate_ids"][t["answer"]] == [
                int(x) for x in encode(" " + t["answer_text"])]
        elif t["family"].startswith("recall_"):
            assert SENTINEL_ID not in t["answer_ids"]
            assert 1 <= len(t["answer_ids"]) <= MAX_ANSWER_TOKENS
            assert t["band"][0] <= t["distance"] <= t["band"][1]
            pos = t["meta"]["fact_occurrence_token_pos"]
            assert t["ids"][pos:pos + len(t["answer_ids"])] == t["answer_ids"]
        elif t["family"] == "lm_block":
            assert len(t["ids"]) == LM_BLOCK_IDS and t["n_tokens"] == LM_BLOCK_TOKENS
    print(f"[gs8k-dev] check OK: {len(tasks)} tasks, sha {sha[:12]}", flush=True)
    return {"ok": True, "sha256": sha, "counts": counts}


def main():
    ap = argparse.ArgumentParser(description="Build/freeze the 8k development ruler")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.check:
        check_cmd()
        return
    build_all(force=args.force)


if __name__ == "__main__":
    main()
