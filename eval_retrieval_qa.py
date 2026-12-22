"""Small QA evaluation for retrieval_qa.py on the stored books.

Positives check (a) top-1 source book, (b) expected answer keyword in the
returned quote, and (c) that the index answered instead of abstaining.
Negatives check abstention.  Run with --hybrid to add SDR-memory doc boosts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from retrieval_qa import QuoteIndex, DEFAULT_STORE, DEFAULT_STREAM_DIR

ROOT = Path(__file__).resolve().parent

# doc substring is matched case-insensitively against the quote's title
QA = [
    # title / author / translator queries
    {"q": "Who wrote Bleak House?", "doc": "Bleak House", "kw": ["dickens"], "type": "author"},
    {"q": "Who wrote The Three Musketeers?", "doc": "three musketeers", "kw": ["dumas"], "type": "author"},
    {"q": "Who wrote Middlemarch?", "doc": "Middlemarch", "kw": ["eliot"], "type": "author"},
    {"q": "Who translated Beowulf?", "doc": "Beowulf", "kw": ["lesslie", "hall"], "type": "author"},
    # entity / passage location queries
    {"q": "Esther Summerson", "doc": "Bleak House", "kw": ["esther"], "type": "entity"},
    {"q": "d'Artagnan", "doc": "three musketeers", "kw": ["artagnan"], "type": "entity"},
    {"q": "Athos Porthos Aramis", "doc": "three musketeers", "kw": ["athos", "porthos", "aramis"], "type": "entity"},
    {"q": "Dorothea Brooke", "doc": "Middlemarch", "kw": ["dorothea"], "type": "entity"},
    {"q": "Grendel", "doc": "Beowulf", "kw": ["grendel"], "type": "entity"},
    {"q": "In Chancery", "doc": "Bleak House", "kw": ["chancery"], "type": "passage"},
    {"q": "H. M. Caldwell Company", "doc": "Middlemarch", "kw": ["caldwell"], "type": "passage"},
    {"q": "George Henry Lewes", "doc": "Middlemarch", "kw": ["lewes"], "type": "passage"},
    # paraphrases / author-by-topic / aliases
    {"q": "Who is the author of the novel about Chancery?", "doc": "Bleak House", "kw": ["dickens"], "type": "author-paraphrase"},
    {"q": "Who created Dorothea Brooke?", "doc": "Middlemarch", "kw": ["eliot"], "type": "author-paraphrase"},
    {"q": "Who translated the epic poem about Grendel?", "doc": "Beowulf", "kw": ["lesslie", "hall"], "type": "author-paraphrase"},
    {"q": "Who wrote the book about Esther Summerson?", "doc": "Bleak House", "kw": ["dickens"], "type": "author-paraphrase"},
    {"q": "character called Esther Summerson", "doc": "Bleak House", "kw": ["esther"], "type": "paraphrase"},
    {"q": "Alexandre Dumas", "doc": "three musketeers", "kw": ["dumas"], "type": "entity"},
    {"q": "Charles Dickens", "doc": "Bleak House", "kw": ["dickens"], "type": "entity"},
    {"q": "JNO LESSLIE HALL", "doc": "Beowulf", "kw": ["hall"], "type": "entity"},
    # negative controls: absent from the stored books -> should abstain
    {"q": "What is the capital of France?", "negative": True, "type": "negative"},
    {"q": "Who wrote Harry Potter?", "negative": True, "type": "negative"},
    {"q": "Who wrote The Great Gatsby?", "negative": True, "type": "negative"},
    {"q": "Who painted the Mona Lisa?", "negative": True, "type": "negative"},
    {"q": "What is the boiling point of water?", "negative": True, "type": "negative"},
    {"q": "how to install a graphics card", "negative": True, "type": "negative"},
    {"q": "who won the world cup in 2022?", "negative": True, "type": "negative"},
    {"q": "quantum chromodynamics lattice", "negative": True, "type": "negative"},
    {"q": "sourdough bread recipe", "negative": True, "type": "negative"},
    {"q": "recipe for chocolate cake", "negative": True, "type": "negative"},
]


def evaluate(idx: QuoteIndex, brain=None, use_memory: bool = False, k: int = 3):
    rows = []
    pos = neg = 0
    pos_doc = pos_kw = pos_ans = neg_abs = 0
    for item in QA:
        res = idx.answer(item["q"], k=k, brain=brain, use_memory=use_memory)
        top = res["top"]
        answered = bool(res["answered"])
        if item.get("negative"):
            neg += 1
            ok = not answered
            neg_abs += int(ok)
            rows.append({"q": item["q"], "type": item["type"], "negative": True,
                         "answered": answered, "pass": ok,
                         "best_title": top["title"] if top else None,
                         "best_score": top["score"] if top else None,
                         "best_coverage": top["coverage"] if top else None})
            continue
        pos += 1
        title = (top or {}).get("title", "")
        quote = (top or {}).get("quote", "")
        doc_ok = bool(top and item["doc"].lower() in title.lower())
        kw_ok = bool(top and any(w.lower() in quote.lower() for w in item["kw"]))
        ok = answered and doc_ok and kw_ok
        pos_doc += int(doc_ok)
        pos_kw += int(kw_ok)
        pos_ans += int(answered)
        rows.append({"q": item["q"], "type": item["type"], "negative": False,
                     "answered": answered, "doc_ok": doc_ok, "kw_ok": kw_ok, "pass": ok,
                     "best_title": title or None,
                     "best_score": top["score"] if top else None,
                     "best_coverage": top["coverage"] if top else None,
                     "best_quote": quote[:120] if quote else None})
    total = len(QA)
    passed = pos_ans + pos_doc + pos_kw + neg_abs  # placeholder, replaced below
    passed = sum(1 for r in rows if r["pass"])
    summary = {
        "n": total,
        "pass_all": f"{passed}/{total}",
        "positives": pos,
        "pos_doc_top1": f"{pos_doc}/{pos}",
        "pos_keyword_in_top_quote": f"{pos_kw}/{pos}",
        "pos_answered": f"{pos_ans}/{pos}",
        "negatives_abstained": f"{neg_abs}/{neg}",
        "mode": "hybrid" if use_memory and brain is not None else "lexical",
        "min_coverage": idx.min_coverage,
        "min_score": idx.min_score,
    }
    return {"summary": summary, "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=str(DEFAULT_STORE))
    ap.add_argument("--stream-dir", default=str(DEFAULT_STREAM_DIR))
    ap.add_argument("--hybrid", action="store_true", help="load OwnBrain and add SDR memory doc boosts")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "retrieval_qa_eval.json"))
    args = ap.parse_args(argv)

    idx = QuoteIndex.from_store(args.store, stream_dir=args.stream_dir)
    mode = "lexical"
    out = {"lexical": evaluate(idx, use_memory=False, k=args.k)}
    if args.hybrid:
        from cortex_v2 import OwnBrain, OwnCortex
        brain = OwnBrain(OwnCortex(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"),
                         memory_path=Path(args.store))
        out["hybrid"] = evaluate(idx, brain=brain, use_memory=True, k=args.k)
        mode = "lexical+hybrid"
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"mode={mode} | saved {args.out}")
    for name, res in out.items():
        s = res["summary"]
        print(f"[{name}] pass {s['pass_all']} | doc {s['pos_doc_top1']} | kw {s['pos_keyword_in_top_quote']} "
              f"| answered {s['pos_answered']} | neg-abstain {s['negatives_abstained']}")
        for r in res["rows"]:
            if not r["pass"]:
                print("  MISS:", r)


if __name__ == "__main__":
    main()
