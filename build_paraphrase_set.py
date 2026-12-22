"""Hand-authored paraphrase / hard-negative stress probe for retrieval_qa.py.

These are natural rewordings of questions about the 4 stored books (plus tricky
absent-book negatives). They are intentionally NOT auto-generated from the
source sentences, and are evaluated with the same eval_qa_set.py harness.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from retrieval_qa import DEFAULT_STREAM_DIR, QuoteIndex, tokenize, query_terms, load_docs_from_store, DEFAULT_STORE

ROOT = Path(__file__).resolve().parent

CASES = [
    # Bleak House
    {"q": "Who penned the long nineteenth-century British novel about a court of equity and a fog-bound city?",
     "doc": "Bleak House", "kw": ["dickens"], "type": "paraphrase_author"},
    {"q": "Who authored the story of an orphan girl raised by a harsh godmother and later employed as a companion?",
     "doc": "Bleak House", "kw": ["dickens"], "type": "paraphrase_author"},
    {"q": "Who wrote the Victorian novel about a Chancery lawsuit that drags on for generations?",
     "doc": "Bleak House", "kw": ["dickens"], "type": "paraphrase_author"},
    # The Three Musketeers
    {"q": "Who created the young Gascon swordsman who goes to Paris to join the king's guards?",
     "doc": "three musketeers", "kw": ["dumas"], "type": "paraphrase_author"},
    {"q": "Who wrote the swashbuckling adventure about three friends and a young recruit in seventeenth-century France?",
     "doc": "three musketeers", "kw": ["dumas"], "type": "paraphrase_author"},
    # Middlemarch
    {"q": "Who is the author of the provincial English novel about a young woman's unhappy first marriage and reformist ambitions?",
     "doc": "Middlemarch", "kw": ["eliot"], "type": "paraphrase_author"},
    {"q": "Who wrote the story of a small-town doctor whose modern ideas put him at odds with his neighbours?",
     "doc": "Middlemarch", "kw": ["eliot"], "type": "paraphrase_author"},
    # Beowulf
    {"q": "Who translated the Old English heroic poem about a warrior who defeats a monster and its mother?",
     "doc": "Beowulf", "kw": ["hall", "lesslie"], "type": "paraphrase_author"},
    {"q": "Who translated the epic poem about a Swedish hero who comes to help a Danish king?",
     "doc": "Beowulf", "kw": ["hall", "lesslie"], "type": "paraphrase_author"},
    # passage / entity paraphrases
    {"q": "In which book does a ward of the court live with her guardian and his young cousins?",
     "doc": "Bleak House", "kw": ["esther", "jarndyce", "bleak"], "type": "paraphrase_passage"},
    {"q": "In which book does a queen appear beside a warrior king in a great hall?",
     "doc": "Beowulf", "kw": ["queen", "hygd", "wealhtheow"], "type": "paraphrase_passage"},
    # tricky negatives: absent novels that overlap in theme with the stored books
    {"q": "Who wrote the story about a detective solving crimes in Victorian London?",
     "negative": True, "type": "paraphrase_negative"},
    {"q": "Which book follows a young boy and an escaped enslaved man travelling down a river?",
     "negative": True, "type": "paraphrase_negative"},
    {"q": "Which poem tells of pilgrims travelling to Canterbury?",
     "negative": True, "type": "paraphrase_negative"},
    {"q": "Who wrote the novel about a sea captain obsessed with hunting a white whale?",
     "negative": True, "type": "paraphrase_negative"},
    {"q": "Who wrote the story of a poor orphan boy who becomes a gentleman in nineteenth-century London?",
     "negative": True, "type": "paraphrase_negative"},
]


def build():
    docs = load_docs_from_store(DEFAULT_STORE)
    idx = QuoteIndex.from_store(DEFAULT_STORE)
    # vocab per doc from index snippets (content terms)
    doc_vocab = {}
    for r in idx.snippets:
        did = r["doc_id"]
        doc_vocab.setdefault(did, set()).update(r["tokens"])
    title_to_doc = {}
    for k, v in docs.items():
        t = str(v.get("title", "")).lower()
        title_to_doc[t] = k
        title_to_doc[re.sub(r"^the\s+", "", t)] = k
    items = []
    overlaps = []
    for i, c in enumerate(CASES):
        item = {
            "id": f"paraphrase-{i:03d}", "type": c["type"], "split": "probe",
            "query": c["q"], "negative": bool(c.get("negative")),
            "source": "hand-authored paraphrase stress probe",
        }
        if not item["negative"]:
            item["doc_title"] = c["doc"]
            item["answer_keywords"] = c["kw"]
            did = title_to_doc.get(c["doc"].lower()) or next(
                (k for t, k in title_to_doc.items() if c["doc"].lower() in t), None)
            if did is not None:
                terms, _ = query_terms(c["q"])
                overlap = sorted(set(terms) & doc_vocab.get(did, set()))
                item["lexical_overlap_terms"] = overlap
                item["overlap_fraction"] = round(len(overlap) / max(1, len(set(terms))), 3)
                overlaps.append(item["overlap_fraction"])
        items.append(item)
    meta = {
        "name": "biobrain_paraphrase_probe_v1",
        "source": "hand-authored paraphrase stress set over the 4 stored books + absent-book negatives",
        "split_rule": "single probe split",
        "counts": {
            "total": len(items),
            "positives": sum(1 for x in items if not x["negative"]),
            "negatives": sum(1 for x in items if x["negative"]),
            "by_type": dict(Counter(x["type"] for x in items)),
            "mean_lexical_overlap_fraction_pos": round(sum(overlaps) / max(1, len(overlaps)), 3),
            "zero_overlap_positives": sum(1 for x in overlaps if x == 0.0),
        },
        "notes": "Hand-authored stress probe; not for tuning a lexical retriever. Rewordings share few/no "
                 "content words with source text; absent-book negatives test over-eager matching.",
    }
    out = {"meta": meta, "items": items}
    path = ROOT / "paraphrase_qa.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path}: {len(items)} items")
    print(json.dumps(meta["counts"], indent=1))
    for it in items:
        if not it["negative"]:
            print(it["id"], "overlap", it["overlap_fraction"], "|", it["lexical_overlap_terms"], "|", it["query"][:80])


if __name__ == "__main__":
    build()
