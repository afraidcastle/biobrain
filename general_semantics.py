"""general_semantics.py — shared utilities for the frozen general-semantics suite.

Frozen protocol v1: Gutenberg unseen split (`data/general_semantics_books/`), 16k
BPE tokenizer of the 16k cortex, token-level scoring, no shared answer pool.
See `general_semantics_protocol.md` for the pre-registered protocol.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

# ---- frozen constants (changing any of these requires a NEW suite version) ----
SUITE_NAME = "general_semantics_v1"
VOCAB_SIZE = 16384
SEED = 20261223
BOOK_IDS = (24, 82, 121, 144, 62, 165)
BOOK_META = {
    24: {"title": "O Pioneers!", "author": "Cather, Willa"},
    82: {"title": "Ivanhoe: A Romance", "author": "Scott, Walter"},
    121: {"title": "Northanger Abbey", "author": "Austen, Jane"},
    144: {"title": "The Voyage Out", "author": "Woolf, Virginia"},
    62: {"title": "A Princess of Mars", "author": "Burroughs, Edgar Rice"},
    165: {"title": "McTeague: A Story of San Francisco", "author": "Norris, Frank"},
}
BOOK_URL = "https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt"
BOOKS_DIR = ROOT / "data" / "general_semantics_books"
TOKENIZER_PATH = ROOT / "corpus_v2" / "bpe_16k.json"
TRAIN_BIN = ROOT / "corpus_v2" / "v2_16k" / "train.bin"
VAL_BIN = ROOT / "corpus_v2" / "v2_16k" / "val.bin"
STREAM_DIR = ROOT / "corpus_v2" / "v2_16k" / "stream"
CHECKPOINT = ROOT / "runs" / "abl_16k_fullkv_gelu_full" / "best.pt"

TASKS_PATH = ROOT / "general_semantics_tasks.jsonl"
TASKS_META_PATH = ROOT / "general_semantics_tasks.meta.json"
CONFIG_PATH = ROOT / "configs" / "general_semantics_suite.json"
RESULTS_PATH = ROOT / "general_semantics_baseline_results.json"
PROTOCOL_DOC = ROOT / "general_semantics_protocol.md"

ITEMS_PER_BOOK = 24          # cloze_open items (= cloze_mc items) per book
PARAPHRASE_PER_BOOK = 12     # cloze items re-rendered as two question wrappers
LM_BLOCK_TOKENS = 1024
LM_BLOCKS_PER_BOOK = 2
LM_CTX = 256
PROMPT_MAX_TOKENS = 180
MIN_PROMPT_TOKENS = 20
MAX_ANSWER_TOKENS = 3
MIN_WORD_LEN = 5
# -------------------------------------------------------------------------------

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
STOP = set("the a an and or but if of to in on at for with from by as is are was were be been being "
           "this that these those it its he she they them his her their him her we you i not no "
           "had has have do does did will would could should can may might must than then so "
           "there here what when where who which how why all any both each few more most other "
           "some such only own same too very just now into over under again further once about "
           "after before between out up down off on".split())
JUNK = ("contents", "project gutenberg", "chapter ", "transcriber")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


_TOK = None


def get_tokenizer():
    """Byte-level BPE tokenizer of the 16k cortex (never trains; frozen file)."""
    global _TOK
    if _TOK is None:
        from tokenizers import Tokenizer
        _TOK = Tokenizer.from_file(str(TOKENIZER_PATH))
        if int(_TOK.get_vocab_size()) != VOCAB_SIZE:
            raise ValueError(f"tokenizer vocab {_TOK.get_vocab_size()} != {VOCAB_SIZE}")
    return _TOK


def encode(text: str) -> list[int]:
    return get_tokenizer().encode(text, add_special_tokens=False).ids


def decode(ids) -> str:
    return get_tokenizer().decode([int(i) for i in ids])


def book_paths(bid: int) -> dict:
    return {
        "raw": BOOKS_DIR / f"pg{bid}.raw.txt",
        "clean": BOOKS_DIR / f"pg{bid}.clean.txt",
        "ids": BOOKS_DIR / f"pg{bid}.ids.npy",
    }


def load_book(bid: int):
    """Return (clean_text, np.uint16 token ids) for a frozen unseen-split book."""
    from corpus_v2 import clean_book

    p = book_paths(bid)
    if not p["raw"].exists():
        raise FileNotFoundError(f"missing unseen-split raw book {p['raw']} (run build_general_semantics.py)")
    if p["clean"].exists() and p["ids"].exists():
        text = p["clean"].read_text(encoding="utf-8")
        ids = np.load(p["ids"])
        return text, ids
    raw = p["raw"].read_text(encoding="utf-8", errors="ignore")
    text, _title, _marked = clean_book(raw)
    ids = np.asarray(encode(text), dtype=np.uint16)
    p["clean"].write_text(text, encoding="utf-8")
    np.save(p["ids"], ids)
    return text, ids


def sentences_of(text: str) -> list[str]:
    """Sentence extraction identical in spirit to build_eval_x10.sentences_of."""
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    out = []
    for s in parts:
        s = re.sub(r"\s+", " ", s).strip()
        ws = WORD_RE.findall(s)
        if not (6 <= len(ws) <= 32) or len(s) > 260:
            continue
        low = s.lower()
        if any(b in low for b in JUNK):
            continue
        if sum(1 for w in ws if len(w) >= 3 and w[0].islower()) < 4:
            continue
        out.append(s)
    return out


def words_lower(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def content_target_ok(word: str) -> bool:
    return (word.isascii() and word.isalpha() and word.islower()
            and len(word) >= MIN_WORD_LEN and word not in STOP)


def boundary_exact(prompt: str, answer: str):
    """(ok, pid, aid): tokenizing prompt+answer == tokenizing prompt ++ answer."""
    pid = encode(prompt)
    aid = encode(answer)
    full = encode(prompt + answer)
    return (pid + aid == full), pid, aid


def contiguous_in_book(book_ids: np.ndarray, seq: list[int]) -> bool:
    """True when `seq` occurs as a contiguous token subsequence of book_ids."""
    n = len(seq)
    arr = np.asarray(book_ids)
    if n == 0 or n > len(arr):
        return False
    hits = np.flatnonzero(arr[: len(arr) - n + 1] == int(seq[0]))
    if len(hits) == 0:
        return False
    cand = hits
    for j in range(1, min(n, 4)):
        cand = cand[arr[cand + j] == int(seq[j])]
        if len(cand) == 0:
            return False
    tgt = np.asarray(seq, dtype=arr.dtype)
    for i in cand[:5000]:
        if np.array_equal(arr[i:i + n], tgt):
            return True
    return False


# ----------------------------- BM25 retrieval --------------------------------

class BM25:
    """Small dependency-free BM25 over a list of documents (token lists)."""

    def __init__(self, docs_words: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = float(k1), float(b)
        self.docs = [list(d) for d in docs_words]
        self.N = len(self.docs)
        self.lengths = np.asarray([len(d) for d in self.docs], dtype=np.float64)
        self.avgdl = float(self.lengths.mean()) if self.N else 0.0
        df = {}
        tf = []
        for d in self.docs:
            c = {}
            for w in d:
                c[w] = c.get(w, 0) + 1
            tf.append(c)
            for w in c:
                df[w] = df.get(w, 0) + 1
        self.tf = tf
        self.df = df
        self.idf = {w: math.log(1.0 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def scores(self, query_words: list[str], exclude: set[int] | None = None) -> list[tuple[int, float]]:
        exclude = exclude or set()
        q = [w for w in query_words if w in self.idf]
        out = []
        for i in range(self.N):
            if i in exclude:
                continue
            c = self.tf[i]
            dl = self.lengths[i] or 1.0
            s = 0.0
            for w in q:
                f = c.get(w, 0)
                if not f:
                    continue
                s += self.idf[w] * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-9)))
            out.append((i, s))
        out.sort(key=lambda x: (-x[1], x[0]))
        return out

    def top(self, query_words, exclude=None, k=1):
        return self.scores(query_words, exclude)[:k]


# ----------------------------- token n-gram LM -------------------------------

class TokenNGram:
    """Interpolated Witten-Bell token n-gram (order 2 or 3) over the train split."""

    def __init__(self, order: int = 2, V: int = VOCAB_SIZE):
        if order not in (2, 3):
            raise ValueError("order must be 2 or 3")
        self.order = int(order)
        self.V = int(V)

    def fit(self, ids: np.ndarray):
        ids = np.asarray(ids).astype(np.int64)
        # keep tokens in range (uint16 stream of the 16k tokenizer is always < V)
        if ids.max(initial=0) >= self.V:
            raise ValueError("token id out of vocab range")
        self.N = int(len(ids))
        self.c1 = np.bincount(ids, minlength=self.V).astype(np.float64)
        # context counts: only tokens that actually have a successor in the fit slice
        self.c1ctx = np.bincount(ids[:-1], minlength=self.V).astype(np.float64)
        self.p1 = (self.c1 + 0.5) / (self.N + 0.5 * self.V)
        k2 = ids[:-1] * self.V + ids[1:]
        self.k2, self.v2 = np.unique(k2, return_counts=True)
        if self.order == 3:
            k3 = (ids[:-2] * self.V + ids[1:-1]) * self.V + ids[2:]
            self.k3, self.v3 = np.unique(k3, return_counts=True)
        return self

    def bigram_count(self, a: int, b: int) -> int:
        key = np.int64(a) * self.V + np.int64(b)
        lo = int(np.searchsorted(self.k2, key))
        if lo < len(self.k2) and int(self.k2[lo]) == int(key):
            return int(self.v2[lo])
        return 0

    def _bigram_row(self, b: int):
        base = np.int64(b) * self.V
        lo = int(np.searchsorted(self.k2, base))
        hi = int(np.searchsorted(self.k2, base + self.V))
        row = np.zeros(self.V, dtype=np.float64)
        if hi > lo:
            row[self.k2[lo:hi] - base] = self.v2[lo:hi]
        c = float(self.c1ctx[b]) if 0 <= b < self.V else 0.0
        T = float(hi - lo)
        if c > 0:
            return (row + T * self.p1) / (c + T)
        return self.p1.copy()

    def row(self, context) -> np.ndarray:
        ctx = [int(t) for t in context]
        if not ctx:
            return self.p1
        if self.order == 2 or len(ctx) < 2:
            return self._bigram_row(ctx[-1])
        a, b = ctx[-2], ctx[-1]
        p2 = self._bigram_row(b)
        base = (np.int64(a) * self.V + b) * self.V
        lo = int(np.searchsorted(self.k3, base))
        hi = int(np.searchsorted(self.k3, base + self.V))
        row = np.zeros(self.V, dtype=np.float64)
        if hi > lo:
            row[self.k3[lo:hi] - base] = self.v3[lo:hi]
        c2ab = float(row.sum())          # occurrences of (a,b) that have a successor in the fit slice
        T3 = float(hi - lo)
        if c2ab > 0:
            return (row + T3 * p2) / (c2ab + T3)
        return p2

    def score_span(self, ctx_ids, ans_ids) -> dict:
        """Pure-numpy scoring of an answer span given context ids."""
        ctx = [int(t) for t in ctx_ids]
        ans = [int(t) for t in ans_ids]
        probs, preds = [], []
        for t in ans:
            p = self.row(ctx[-(self.order - 1):])
            probs.append(float(p[t]))
            preds.append(int(np.argmax(p)))
            ctx.append(t)
        nll = -sum(math.log(max(pr, 1e-300)) for pr in probs)
        return {
            "nll": nll,
            "nll_per_token": nll / max(len(ans), 1),
            "n_tokens": len(ans),
            "first_token_top1": int(bool(preds) and preds[0] == ans[0]),
            "span_exact_top1": int(bool(preds) and all(p == a for p, a in zip(preds, ans))),
            "pred_ids": preds,
        }


# ----------------------------- statistics ------------------------------------

def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [round(max(0.0, (c - h) / den), 4), round(min(1.0, (c + h) / den), 4)]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return min(1.0, p)


def mde_pp(p: float, n: int) -> float:
    """Approximate minimum detectable effect (paired, alpha=.05, power=.8)."""
    return round(2.8 * math.sqrt(2 * max(p * (1 - p), 0.01) / max(n, 1)) * 100.0, 2)


def book_bootstrap_paired(rows, base_by_id, field: str = "correct", n_boot: int = 2000, seed: int = 1234):
    """Book-cluster bootstrap CI for mean(rows[field] - base[field]) and macro acc."""
    books = sorted({str(r["book"]) for r in rows})
    if not books:
        return None
    by_book = {b: [r for r in rows if str(r["book"]) == b] for b in books}
    rng = random.Random(seed)
    diffs, macros, deltas = [], [], []
    n = len(rows)
    for _ in range(int(n_boot)):
        sample = [rng.choice(books) for _ in books]
        dsum, dcnt = 0.0, 0
        accs, nlls, nll_base = [], [], []
        for b in sample:
            rs = by_book[b]
            accs.append(sum(float(r.get(field) or 0) for r in rs) / max(len(rs), 1))
            for r in rs:
                br = base_by_id.get(r["id"])
                if br is not None and r.get(field) is not None and br.get(field) is not None:
                    dsum += float(r[field]) - float(br[field])
                    dcnt += 1
                if r.get("nll_per_token") is not None:
                    nlls.append(r["nll_per_token"])
                    if br is not None and br.get("nll_per_token") is not None:
                        nll_base.append(br["nll_per_token"])
                    else:
                        nll_base.append(r["nll_per_token"])
        diffs.append(dsum / max(dcnt, 1))
        macros.append(float(np.mean(accs)))
        if nlls:
            deltas.append(float(np.mean(nlls) - np.mean(nll_base)))
    out = {
        "macro_ci": [round(float(np.quantile(macros, 0.025)), 4), round(float(np.quantile(macros, 0.975)), 4)],
        "paired_diff_ci": [round(float(np.quantile(diffs, 0.025)), 4), round(float(np.quantile(diffs, 0.975)), 4)],
    }
    if deltas:
        out["nll_delta_ci"] = [round(float(np.quantile(deltas, 0.025)), 4), round(float(np.quantile(deltas, 0.975)), 4)]
    return out
