"""Evaluate retrieval_qa.QuoteIndex on the systematically built qa_set.json.

Metrics:
- positives: answered, top-1 doc correct, answer keyword in top quote, strict pass
- negatives: abstained
- reported overall, by split (dev/test), and by question type
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from retrieval_qa import QuoteIndex, DEFAULT_STORE, DEFAULT_STREAM_DIR

ROOT = Path(__file__).resolve().parent


def evaluate(idx: QuoteIndex, qa: dict, brain=None, use_memory: bool = False):
    rows = []
    for it in qa["items"]:
        res = idx.answer(it["query"], k=3, brain=brain, use_memory=use_memory)
        top = res["top"]
        answered = bool(res["answered"])
        if it["negative"]:
            row = {"id": it["id"], "type": it["type"], "split": it["split"],
                   "negative": True, "answered": answered, "pass": not answered,
                   "best_title": top["title"] if top else None,
                   "score": top["score"] if top else None,
                   "coverage": top["coverage"] if top else None,
                   "query": it["query"]}
        else:
            title = (top or {}).get("title", "")
            quote = (top or {}).get("quote", "")
            top_doc = (top or {}).get("doc_id")
            docid_ok = bool(not it.get("doc_id") or (top_doc is not None and str(top_doc) == str(it.get("doc_id"))))
            doc_ok = bool(top and it.get("doc_title") and
                          it["doc_title"].lower() in title.lower() and docid_ok)
            kw_ok = bool(top and any(k.lower() in quote.lower() for k in it["answer_keywords"]))
            ok = answered and doc_ok and kw_ok
            row = {"id": it["id"], "type": it["type"], "split": it["split"],
                   "negative": False, "answered": answered, "doc_ok": doc_ok,
                   "doc_id_ok": docid_ok, "expected_doc_id": it.get("doc_id"),
                   "best_doc_id": top_doc,
                   "kw_ok": kw_ok, "pass": ok,
                   "best_title": title or None,
                   "score": top["score"] if top else None,
                   "coverage": top["coverage"] if top else None,
                   "best_quote": quote[:140] if quote else None,
                   "query": it["query"]}
        rows.append(row)

    def summarize(subset):
        pos = [r for r in subset if not r["negative"]]
        neg = [r for r in subset if r["negative"]]
        p_ans = sum(r["answered"] for r in pos)
        p_doc = sum(r.get("doc_ok", False) for r in pos)
        p_kw = sum(r.get("kw_ok", False) for r in pos)
        p_pass = sum(r["pass"] for r in pos)
        n_abs = sum(r["pass"] for r in neg)
        total = len(subset)
        passed = p_pass + n_abs
        return {
            "n": total,
            "positives": len(pos), "pos_answered": p_ans,
            "pos_doc_top1": p_doc, "pos_kw_in_quote": p_kw, "pos_pass": p_pass,
            "negatives": len(neg), "neg_abstained": n_abs,
            "overall_pass": passed,
            "overall_acc": round(passed / total, 4) if total else 0.0,
            "pos_acc": round(p_pass / len(pos), 4) if pos else 0.0,
            "neg_abstain_rate": round(n_abs / len(neg), 4) if neg else 0.0,
        }

    by_type = {}
    for t in sorted(set(r["type"] for r in rows)):
        by_type[t] = summarize([r for r in rows if r["type"] == t])
    overall = summarize(rows)
    splits = {s: summarize([r for r in rows if r["split"] == s])
              for s in sorted(set(r["split"] for r in rows))}
    return {
        "mode": "hybrid" if use_memory and brain is not None else "lexical",
        "overall": overall,
        "splits": splits,
        "by_type": by_type,
        "rows": rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-set", default=str(ROOT / "qa_set.json"))
    ap.add_argument("--store", default=str(DEFAULT_STORE))
    ap.add_argument("--stream-dir", default=str(DEFAULT_STREAM_DIR))
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "qa_set_results.json"))
    args = ap.parse_args(argv)
    qa = json.loads(Path(args.qa_set).read_text(encoding="utf-8"))
    if qa.get("meta", {}).get("index_mode") == "unseen_stream":
        from build_qa_set import AUTHORS
        docs = {}
        for i, bid in enumerate(qa["meta"]["book_ids"]):
            a = AUTHORS[bid]
            docs[str(i)] = {
                "source": "corpus_v2", "id": bid, "title": a["title"],
                "url": f"https://www.gutenberg.org/ebooks/{bid}", "license": "public domain",
                "text": "",
            }
        idx = QuoteIndex(docs, stream_dir=args.stream_dir)
    else:
        idx = QuoteIndex.from_store(args.store, stream_dir=args.stream_dir)
    out = {"lexical": evaluate(idx, qa, use_memory=False)}
    if args.hybrid:
        from cortex_v2 import OwnBrain, OwnCortex
        brain = OwnBrain(OwnCortex(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"),
                         memory_path=Path(args.store))
        out["hybrid"] = evaluate(idx, qa, brain=brain, use_memory=True)
    # Provenance (minimal, additive; existing numeric rows unchanged).
    try:
        import hashlib, time
        from provenance import file_sha256, store_block, git_rev
        from live import EpisodicMemory
        store_p = Path(args.store)
        sb = None
        if qa.get("meta", {}).get("index_mode") != "unseen_stream" and store_p.exists():
            m = EpisodicMemory.load(store_p, "cpu")
            d = store_block(m, store_p)
            sb = {k: d[k] for k in ("path", "file_sha256", "file_bytes", "content_sha256",
                                    "rows", "n_docs", "key_mode", "sdr_k")}
        out["provenance"] = {
            "schema": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "command": "python3.13 eval_qa_set.py",
            **git_rev(ROOT),
            "qa_set": {"path": str(args.qa_set), "sha256": file_sha256(args.qa_set),
                       "meta": qa.get("meta", {})},
            "store": sb,
            "stream_dir": args.stream_dir,
            "indexed_docs": len(idx.docs),
            "code_hashes": {f: file_sha256(ROOT / f) for f in
                            ("retrieval_qa.py", "eval_qa_set.py", "build_qa_set.py")},
            "mode": "hybrid" if args.hybrid else "lexical",
        }
    except Exception as e:
        out["provenance"] = {"error": f"{type(e).__name__}: {e}"}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for mode, res in out.items():
        if not isinstance(res, dict) or "overall" not in res:
            continue
        o = res["overall"]
        print(f"\n[{mode}] overall {o['overall_pass']}/{o['n']} ({o['overall_acc']:.1%}) | "
              f"pos pass {o['pos_pass']}/{o['positives']} (doc {o['pos_doc_top1']}, kw {o['pos_kw_in_quote']}, "
              f"answered {o['pos_answered']}) | neg abstain {o['neg_abstained']}/{o['negatives']}")
        for s, x in res["splits"].items():
            print(f"  {s}: {x['overall_pass']}/{x['n']} ({x['overall_acc']:.1%}) | "
                  f"pos {x['pos_pass']}/{x['positives']} | neg {x['neg_abstained']}/{x['negatives']}")
        print("  by type:")
        for t, x in res["by_type"].items():
            extra = (f"doc {x['pos_doc_top1']} kw {x['pos_kw_in_quote']} ans {x['pos_answered']} pass {x['pos_pass']}"
                     if x["positives"] else f"abstain {x['neg_abstained']}/{x['negatives']}")
            print(f"    {t:28s} {x['overall_pass']:3d}/{x['n']:3d} | {extra}")
    return 0


if __name__ == "__main__":
    main()
