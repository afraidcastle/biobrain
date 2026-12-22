"""bpe_vocab.py — small byte-level BPE for the BioBrain corpora (roadmap item E).

Pure-Python BPE with GPT-2-style pre-tokenisation (an optional leading space is
part of the word token, so word boundaries stay known). Vocabulary layout:

    0..255    raw bytes
    256       EOS / padding
    257..     learned merges, in rank order (new id = 257 + rank)

Every string encodes (0% OOV) and round-trips through bytes, so content words
that the V=500 word vocabulary drops are represented as subword pieces instead.

Usage
    python3.13 bpe_vocab.py --train --pretrain_docs 20 --merges 768
    python3.13 bpe_vocab.py --stats --books 101 102
"""
import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

CORPUS = Path("corpus_big.txt")
BPE_VOCAB = Path("bpe_vocab.json")
EOS = 256

# GPT-2-ish pre-tokeniser: optional leading space + letters / digits / punct, or whitespace
PRETOK = re.compile(r" ?[A-Za-z']+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def merge_pair(ids, pair, new_id):
    out = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPE:
    def __init__(self, merges=None):
        self.merges = [tuple(int(x) for x in m) for m in (merges or [])]
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.cache = {}

    # ------------------------------------------------------------- training
    def train(self, text, n_merges=768, min_freq=2, verbose=True):
        t0 = time.time()
        wf = Counter(PRETOK.findall(text))
        words = []
        for w, c in wf.items():
            if c < min_freq:
                continue
            ids = tuple(w.encode("utf-8"))
            if len(ids) < 2:
                continue
            words.append([ids, c])
        pair_count = Counter()
        pair_words = {}
        for wi, (ids, c) in enumerate(words):
            seen = set()
            for p in zip(ids, ids[1:]):
                pair_count[p] += c
                if p not in seen:
                    seen.add(p)
                    pair_words.setdefault(p, set()).add(wi)
        if verbose:
            print(f"[bpe] {len(words)} kept pretokens from {len(wf)} unique "
                  f"({len(text)/1e6:.1f} M chars) in {time.time()-t0:.1f}s", flush=True)
        for m in range(n_merges):
            if not pair_count:
                break
            best, cnt = max(pair_count.items(), key=lambda kv: (kv[1], kv[0]))
            if cnt < 2:
                break
            new_id = 257 + len(self.merges)
            self.merges.append(best)
            affected = list(pair_words.pop(best, ()))
            touched = {}
            for wi in affected:
                ids, c = words[wi]
                for p in zip(ids, ids[1:]):
                    pair_count[p] -= c
                nid = merge_pair(ids, best, new_id)
                words[wi][0] = nid
                for p in zip(nid, nid[1:]):
                    pair_count[p] += c
                    touched.setdefault(p, set()).add(wi)
            for p, ws in touched.items():
                pair_words.setdefault(p, set()).update(ws)
            # zero-count pairs stay in the counters but can never win a merge
            if verbose and (m + 1) % 200 == 0:
                print(f"  merge {m+1}: best {best} cnt {cnt} -> {new_id} "
                      f"({time.time()-t0:.1f}s)", flush=True)
        self.rank = {p: i for i, p in enumerate(self.merges)}
        self.cache = {}
        if verbose:
            print(f"[bpe] trained {len(self.merges)} merges, vocab_size {self.vocab_size} "
                  f"in {time.time()-t0:.1f}s", flush=True)
        return self

    # ------------------------------------------------------------- encoding
    @property
    def vocab_size(self):
        return 257 + len(self.merges)

    def _encode_pretoken(self, tok):
        hit = self.cache.get(tok)
        if hit is not None:
            return hit
        ids = list(tok.encode("utf-8"))
        while len(ids) >= 2:
            best_r = None
            best_p = None
            for p in zip(ids, ids[1:]):
                r = self.rank.get(p)
                if r is not None and (best_r is None or r < best_r):
                    best_r, best_p = r, p
            if best_p is None:
                break
            ids = list(merge_pair(ids, best_p, 257 + best_r))
        out = tuple(ids)
        self.cache[tok] = out
        return out

    def encode(self, text):
        out = []
        for tok in PRETOK.findall(text):
            out.extend(self._encode_pretoken(tok))
        return out

    def encode_word(self, word, leading_space=True):
        """Token ids of a single word (with its GPT-2-style leading space)."""
        return list(self._encode_pretoken((" " + word) if leading_space else word))

    def encode_sentence(self, words, eos=True):
        ids = []
        for i, w in enumerate(words):
            ids.extend(self.encode_word(w, leading_space=(i > 0)))
        if eos:
            ids.append(EOS)
        return ids

    def decode(self, ids):
        b = bytearray()
        for i in ids:
            if i == EOS:
                continue
            stack = [i]
            while stack:
                j = stack.pop()
                if j < 256:
                    b.append(j)
                elif j != EOS:
                    a, c = self.merges[j - 257]
                    stack.append(c)
                    stack.append(a)
        return b.decode("utf-8", errors="ignore")

    # ------------------------------------------------------------ persistence
    def save(self, path=BPE_VOCAB):
        Path(path).write_text(json.dumps({
            "version": 1, "eos": EOS, "merges": [list(m) for m in self.merges],
        }), encoding="utf-8")

    @classmethod
    def load(cls, path=BPE_VOCAB):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["merges"])


# ------------------------------------------------------------------ corpus io
def parse_raw_books(path=CORPUS):
    """Raw lowercased text per Gutenberg book (same split as live.parse_books)."""
    raw = Path(path).read_text(encoding="utf-8", errors="ignore")
    chunks = raw.split("*** START")
    docs = []
    if len(chunks) > 1:
        for ch in chunks[1:]:
            end = ch.rfind("*** END")
            docs.append(ch[:end] if end > 0 else ch)
    else:
        docs.append(raw)
    return [d.lower() for d in docs]


def sentences(book_text):
    """Same sentence filter as live.parse_books ([a-z']+ words, 3..40 of them)."""
    sents = []
    for s in re.split(r"(?<=[.!?])\s+", book_text):
        ws = re.findall(r"[a-z']+", s)
        if 3 <= len(ws) <= 40:
            sents.append(ws)
    return sents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--pretrain_docs", type=int, default=20)
    ap.add_argument("--merges", type=int, default=768)
    ap.add_argument("--bpe_chars", type=int, default=4_000_000)
    ap.add_argument("--books", type=int, nargs="*", default=[101, 102])
    ap.add_argument("--show", type=str, default=None, help="print the tokenisation of a string")
    ap.add_argument("--out", type=str, default="bpe_vocab.json")
    args = ap.parse_args()

    if args.train:
        docs = parse_raw_books()[:args.pretrain_docs]
        per = max(1, args.bpe_chars // max(1, len(docs)))
        text = "".join(d[:per] for d in docs)
        bpe = BPE().train(text, n_merges=args.merges)
        bpe.save(args.out)
        print(f"[saved] {args.out}: vocab_size {bpe.vocab_size} ({len(bpe.merges)} merges)")

    if args.show:
        bpe = BPE.load(args.out)
        ids = bpe.encode(args.show)
        print(f"[show] {len(ids)} tokens: " + " | ".join(
            repr(bpe.decode([i])) for i in ids[:60]))
        print(f"[roundtrip] {bpe.decode(ids) == args.show}")

    if args.stats:
        raise SystemExit("stats moved to bpe_eval.py (needs the word vocab too)")


if __name__ == "__main__":
    main()
