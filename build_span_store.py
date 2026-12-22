"""Build SpanStore v4 verbatim artifacts from the memory book config.

Examples:
  python3.13 build_span_store.py --limit 4 --out cortex_v2/span_memory_16k.pt
  python3.13 build_span_store.py --out cortex_v2/span_memory_16k_x10.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from span_store import SpanStore, cortex_fingerprint
from scale_memory_x10 import tokens_for_book, load_books


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/memory_x10_books.json"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "cortex_v2/span_memory_16k_x10.pt"))
    ap.add_argument("--tokenizer", default=str(ROOT / "corpus_v2/bpe_16k.json"))
    ap.add_argument("--checkpoint", default=str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"))
    ap.add_argument("--suffix-len", type=int, default=8)
    ap.add_argument("--min-suffix", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    books = load_books()
    if args.limit is not None:
        books = books[:int(args.limit)]
    tok = Tokenizer.from_file(args.tokenizer)
    ss = SpanStore(suffix_len=args.suffix_len, min_suffix=args.min_suffix)
    for b in books:
        idx = int(b["index"])
        ids = tokens_for_book(b, tok)
        ss.add_doc(idx, ids, meta={
            "id": str(b["id"]), "title": b.get("title"),
            "index": idx, "token_source": b.get("token_source"),
            "url": b.get("url"),
        })
        print(f"[span] doc {idx} pg{b['id']} {str(b.get('title'))[:35]:35s} tokens={len(ids)}", flush=True)
    fp = cortex_fingerprint(args.checkpoint, args.tokenizer)
    ss.meta.update({
        "name": Path(args.out).stem,
        "source": "configs/memory_x10_books.json",
        "n_books": len(books),
        "cortex_fingerprint": fp,
        "checkpoint": str(args.checkpoint),
        "tokenizer": str(args.tokenizer),
    })
    out = Path(args.out)
    ss.save(out, allow_protected_write=True)
    print(f"[span] wrote {out} docs={ss.n_docs} tokens={len(ss)} bytes={out.stat().st_size} "
          f"sha={ss.content_sha256()[:16]} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
