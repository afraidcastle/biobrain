"""Build a reproducible extractive QA benchmark over the stored BioBrain books.

Positives are constructed automatically from the 4 indexed books (metadata,
author-by-topic, entity, and cloze sentence items) with provenance spans.
Negatives are constructed from the *unindexed* stream books in corpus_v2/stream
(queries/sentences that the index should abstain on).

Output: qa_set.json with a stratified dev/test split.
Rebuild with: python3.13 build_qa_set.py
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from retrieval_qa import (
    DEFAULT_STORE, DEFAULT_STREAM_DIR, STOPWORDS, AUTHOR_WORDS,
    _clean_text, load_docs_from_store, tokenize, _stem,
)

ROOT = Path(__file__).resolve().parent
SEED = 20261222

# Verified author/translator ground truth for the 4 indexed books
# (parsed from title pages; used only as QA labels, not retrieval features).
AUTHORS = {
    "1023": {"name": "Charles Dickens", "kw": ["dickens"], "role": "author"},
    "1257": {"name": "Alexandre Dumas", "kw": ["dumas"], "role": "author"},
    "145": {"name": "George Eliot", "kw": ["eliot"], "role": "author"},
    "16328": {"name": "J. Lesslie Hall", "kw": ["lesslie", "hall"], "role": "translator"},
    # Unseen-book evaluation books (not in the active 16k episodic store)
    "1661": {"name": "Arthur Conan Doyle", "kw": ["doyle", "conan"], "role": "author",
             "title": "The Adventures of Sherlock Holmes"},
    "2465": {"name": "Prosper Merimee", "kw": ["merimee"], "role": "author", "title": "Carmen"},
    "5122": {"name": "John Fox, Jr.", "kw": ["fox"], "role": "author",
             "title": "The Trail of the Lonesome Pine"},
    "59892": {"name": "Donn Byrne", "kw": ["byrne"], "role": "author",
              "title": "Changeling and Other Stories"},
}
UNSEEN_BOOK_IDS = ["1661", "2465", "5122", "59892"]

BAD_SENTENCE_MARKERS = (
    "project gutenberg", "gutenberg", "ebook", "copyright", "transcriber", "***",
    "illustration", "footnote", "contents", "chapter", "preface", "table of ",
    "produced by", "distributed proofreading", "proofreading team", "online distributed",
    "language:", "credits", "end of the project", "start of the project",
    "publishers", "publisher", "printed by",
)
COMMON_CAPS = set("""the a an and or but if of in on at to for with about from by as is are was were be been being
do does did can could would should will shall may might must i you he she it we they his her their our your my me
chapter contents preface project gutenberg mr mrs miss sir madam lady lord king queen prince princess doctor
thou thee thy ye hath doth this that these those there here what who whom whose which when where why how
one two three four five six seven eight nine ten first last next another every some many all no not
yes oh ah well so then now thus hence therefore yet still also too very more most other others such same
he she it they we you i him her them us his hers its their our your my mine own self himself herself themselves
""".split())
CAP_PHRASE_RE = re.compile(r"\b[A-Z][a-zA-Z'\-]{2,}(?:\s+[A-Z][a-zA-Z'\-]{2,}){0,2}\b")


def clean_sentences(text: str, min_len=45, max_len=280, limit=None):
    """Yield (offset, sentence) clean sentence spans from book text."""
    out = []
    for m in re.finditer(r"[^.!?\n][^.!?]{20,360}[.!?]", text):
        sent = re.sub(r"\s+", " ", m.group(0)).strip()
        low = sent.lower()
        if not (min_len <= len(sent) <= max_len):
            continue
        if any(x in low for x in BAD_SENTENCE_MARKERS):
            continue
        if "{" in sent or "}" in sent or "_" in sent:
            continue
        if low.startswith("list of") or sent.count(" — ") >= 2:
            continue
        if sum(c.isalpha() for c in sent) < 25:
            continue
        alpha = sum(c.isalpha() for c in sent)
        if alpha and sum(c.isupper() for c in sent) / alpha > 0.45:
            continue
        out.append((m.start(), sent))
        if limit and len(out) >= limit:
            break
    return out


def split_for(counter: int) -> str:
    return "test" if counter % 10 in (0, 3, 7) else "dev"


def build(seed=None, out_path=None, name="biobrain_extractive_qa_v1", book_ids=None,
          store_path=None, all_store_docs=False, neg_books=None,
          entity_per_doc=10, cloze_per_doc=10):
    seed = SEED if seed is None else int(seed)
    rng = random.Random(seed)
    stream_dir = Path(DEFAULT_STREAM_DIR)
    indexed = {}
    if book_ids:
        book_ids = [str(x) for x in book_ids]
        meta_pre = {}
        for i, bid in enumerate(book_ids):
            a = AUTHORS[bid]
            p = stream_dir / f"pg{bid}.txt"
            assert p.exists(), f"missing stream book pg{bid}.txt"
            indexed[str(i)] = {
                "doc_id": str(i), "id": bid, "title": a["title"],
                "text": _clean_text(p.read_text(encoding="utf-8", errors="ignore")),
                "url": f"https://www.gutenberg.org/ebooks/{bid}",
            }
            meta_pre[bid] = "unseen"
        indexed_ids = set(book_ids)
        store_mode = False
    else:
        docs = load_docs_from_store(store_path or DEFAULT_STORE)
        try:
            cm = json.loads((ROOT / "corpus_v2" / "meta.json").read_text(encoding="utf-8"))
            meta_titles = {str(b["id"]): b.get("title", "") for b in cm.get("books", [])}
        except Exception:
            meta_titles = {}
        for doc_id, info in docs.items():
            bid = str(info.get("id"))
            p = stream_dir / f"pg{bid}.txt"
            if p.exists():
                text = _clean_text(p.read_text(encoding="utf-8", errors="ignore"))
            else:
                rp = ROOT / "data" / "gutenberg_raw" / f"pg{bid}.txt"
                if rp.exists():
                    from corpus_v2 import clean_book
                    t, _ti, _ma = clean_book(rp.read_text(encoding="utf-8", errors="ignore"))
                    text = _clean_text(t)
                else:
                    text = _clean_text(str(info.get("text") or ""))
            indexed[str(doc_id)] = {
                "doc_id": str(doc_id), "id": bid,
                "title": info.get("title") or meta_titles.get(bid, f"pg{bid}"),
                "text": text, "url": info.get("url", ""),
            }
        indexed_ids = {v["id"] for v in indexed.values()}
        book_ids = [v["id"] for v in indexed.values()]
        store_mode = True
    unindexed_files = [p for p in sorted(stream_dir.glob("pg*.txt"))
                       if p.stem.replace("pg", "") not in indexed_ids]
    if all_store_docs:
        assert len(indexed) >= 1 and (unindexed_files or neg_books), "expected indexed books and negative books"
    else:
        assert len(indexed) == 4 and unindexed_files, "expected 4 indexed books and unindexed stream books"

    # Document-level token frequencies for discriminative term selection
    doc_counts = {}
    doc_df = defaultdict(set)
    for did, d in indexed.items():
        toks = tokenize(d["text"])
        doc_counts[did] = Counter(toks)
        for t in set(toks):
            doc_df[t].add(did)
    sentence_pools = {did: clean_sentences(d["text"]) for did, d in indexed.items()}

    items = []
    type_counter = Counter()

    def add_item(itype, query, **kw):
        idx = type_counter[itype]
        type_counter[itype] += 1
        item = {"id": f"{itype}-{idx:03d}", "type": itype, "split": split_for(idx),
                "query": query}
        item.update(kw)
        items.append(item)

    # 1) Metadata author/translator questions --------------------------------
    for did, d in indexed.items():
        a = AUTHORS.get(d["id"])
        if not a:
            continue
        title = d["title"]
        if a["role"] == "translator":
            qs = [f"Who translated {title}?", f"Who is the translator of {title}?"]
        else:
            qs = [f"Who wrote {title}?", f"Who is the author of {title}?",
                  f"Who is the writer of {title}?"]
        for q in qs:
            add_item("author_metadata", q, doc_id=did, doc_title=title, id_=d["id"],
                     answer_keywords=a["kw"], answer_name=a["name"], negative=False,
                     source="title page metadata")

    # 2) Author-by-topic questions (paraphrase templates) --------------------
    author_templates = [
        "Who wrote the book that mentions {term}?",
        "Who is the author of the novel featuring {term}?",
        "Which author created the story containing {term}?",
    ]
    for did, d in indexed.items():
        a = AUTHORS.get(d["id"])
        if not a:
            continue
        cands = []
        for t, c in doc_counts[did].items():
            if len(t) < 5 or not t.isalpha():
                continue
            if t in STOPWORDS or t in AUTHOR_WORDS:
                continue
            if doc_df[t] != {did}:
                continue
            if c < 4:
                continue
            cands.append((t, c))
        cands.sort()
        picked = rng.sample(cands, min(4, len(cands)))
        for j, (term, _) in enumerate(picked):
            for k, tmpl in enumerate(author_templates[:2]):
                q = tmpl.format(term=term)
                add_item("author_topic", q, doc_id=did, doc_title=d["title"], id_=d["id"],
                         answer_keywords=a["kw"], answer_name=a["name"], term=term,
                         negative=False, source="doc-specific term")

    # 3) Entity / passage-location questions ---------------------------------
    entity_templates = [
        "Which book mentions {entity}?",
        "In which book does {entity} appear?",
        "Which book features {entity}?",
    ]
    for did, d in indexed.items():
        pool = sentence_pools[did]
        ent_sents = defaultdict(set)
        for _, sent in pool:
            for ent in CAP_PHRASE_RE.findall(sent):
                ent = re.sub(r"['\u2019]s$", "", ent.strip()).strip()
                if 4 <= len(ent) <= 40 and len(ent.split()) <= 3:
                    ent_sents[ent].add(sent)
        other_texts = [o["text"].lower() for odid, o in indexed.items() if odid != did]
        other_word_sets = [set(tokenize(o["text"])) for odid, o in indexed.items() if odid != did]
        candidates = []
        for ent, sents in ent_sents.items():
            if len(sents) < 2:
                continue
            words = ent.split()
            if any(w.lower() in COMMON_CAPS for w in words):
                continue
            # fast single-token filter against other books
            if " " not in ent and any(_stem(ent.lower()) in os for os in other_word_sets):
                continue
            candidates.append((ent, sorted(sents)))
        rng.shuffle(candidates)
        made = 0
        for ent, sents in candidates:
            if made >= entity_per_doc:
                break
            if " " in ent and any(ent.lower() in ot for ot in other_texts):
                continue
            sent = rng.choice(sents)
            tmpl = entity_templates[made % len(entity_templates)]
            toks = [w.lower() for w in ent.split() if len(w) >= 4]
            kws = [ent.lower()]
            longest = max(toks, key=len) if toks else None
            if longest and longest != ent.lower():
                kws.append(longest)
            if ent.lower().endswith("s") and len(ent) > 5 and ent.lower()[:-1] not in kws:
                kws.append(ent.lower()[:-1])
            add_item("entity", tmpl.format(entity=ent), doc_id=did, doc_title=d["title"],
                     id_=d["id"], answer_keywords=kws,
                     answer_span=sent, negative=False, source="unique proper noun")
            made += 1

    # 4) Cloze sentence completion (mask a content word) ---------------------
    for did, d in indexed.items():
        sents = [(0, s) for _, s in sentence_pools[did] if 70 <= len(s) <= 240]
        rng.shuffle(sents)
        made = 0
        for off, sent in sents:
            if made >= cloze_per_doc:
                break
            words = re.findall(r"[A-Za-z][A-Za-z'\-]{3,}", sent)
            cand = [w for w in words
                    if len(w) >= 4 and w.lower() not in STOPWORDS
                    and w.lower() not in AUTHOR_WORDS and _stem(w.lower()) not in STOPWORDS]
            if not cand:
                continue
            # choose a moderately informative unique word (not first/last)
            cand = [w for w in cand if sent.lower().count(w.lower()) == 1]
            if not cand:
                continue
            ans = rng.choice(cand)
            blanked = re.sub(r"\b" + re.escape(ans) + r"\b", "____", sent, count=1)
            # require enough remaining content terms for retrieval
            qterms = tokenize(blanked)
            qterms = [t for t in qterms if t not in STOPWORDS and len(t) > 1]
            if len(qterms) < 5:
                continue
            if re.search(r"\b" + re.escape(ans.lower()) + r"\b", blanked.lower()):
                continue
            add_item("cloze", blanked, doc_id=did, doc_title=d["title"], id_=d["id"],
                     answer_keywords=[ans.lower()], answer_span=sent,
                     answer_word=ans, negative=False, source="masked content word")
            made += 1

    # 5) Hard negatives from unindexed books: absent-term questions ----------
    indexed_vocab = set()
    for did in indexed:
        indexed_vocab |= set(doc_counts[did])
    unindexed_info = []
    unindexed_vocab = Counter()
    if neg_books:
        for bid in neg_books:
            bid = str(bid)
            p = stream_dir / f"pg{bid}.txt"
            if p.exists():
                txt = _clean_text(p.read_text(encoding="utf-8", errors="ignore"))
            else:
                rp = ROOT / "data" / "gutenberg_raw" / f"pg{bid}.txt"
                if not rp.exists():
                    continue
                from corpus_v2 import clean_book
                t, _ti, _ma = clean_book(rp.read_text(encoding="utf-8", errors="ignore"))
                txt = _clean_text(t)
            toks = tokenize(txt)
            unindexed_vocab.update(toks)
            unindexed_info.append((bid, txt))
    else:
        for p in unindexed_files:
            txt = _clean_text(p.read_text(encoding="utf-8", errors="ignore"))
            toks = tokenize(txt)
            unindexed_vocab.update(toks)
            unindexed_info.append((p.stem.replace("pg", ""), txt))
    absent_terms = sorted(t for t, c in unindexed_vocab.items()
                          if len(t) >= 6 and t.isalpha() and c >= 3 and t not in indexed_vocab)
    rng.shuffle(absent_terms)
    abs_templates = ["Which book mentions {term}?", "Who wrote the book that mentions {term}?"]
    for i, term in enumerate(absent_terms[:20]):
        add_item("negative_absent_term", abs_templates[i % 2].format(term=term),
                 negative=True, term=term, source="term absent from indexed books")

    # 6) Hard negatives: unindexed-book sentences (should abstain) -----------
    made = 0
    rng.shuffle(unindexed_info)
    for bid, txt in unindexed_info:
        for off, sent in clean_sentences(txt, min_len=80, max_len=220):
            if made >= 20:
                break
            words = tokenize(sent)
            if len([w for w in words if w not in STOPWORDS and len(w) > 2]) < 7:
                continue
            # skip if sentence shares too many content terms with indexed docs (too easy?)
            add_item("negative_unindexed_sentence", sent, negative=True,
                     unindexed_id=bid, source="sentence from unindexed book")
            made += 1
        if made >= 20:
            break

    # Deduplicate identical (type, query)
    seen = set()
    deduped = []
    for it in items:
        key = (it["type"], it["query"].lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(it)
    items = deduped

    # Recompute stratified splits after dedupe
    counters = Counter()
    for it in items:
        c = counters[it["type"]]
        counters[it["type"]] += 1
        it["split"] = split_for(c)

    # Validation assertions
    for it in items:
        if it["negative"]:
            continue
        assert "doc_id" in it and "answer_keywords" in it
        if it["type"] == "cloze":
            ans = it["answer_word"].lower()
            assert not re.search(r"\b" + re.escape(ans) + r"\b", it["query"].lower()), it
            assert ans in it["answer_span"].lower()

    meta = {
        "name": name,
        "seed": seed,
        "index_mode": "unseen_stream" if book_ids and not store_mode else "active_store",
        "book_ids": list(book_ids),
        "source": ("all store docs: " if all_store_docs else "4 indexed books: ") + ", ".join(
            f"{d['title']} (pg{d['id']})" for d in indexed.values()),
        "negatives_source": (f"{len(neg_books)} configured books + absent-term vocabulary"
                             if neg_books else
                             f"{len(unindexed_files)} non-indexed stream books + absent-term vocabulary"),
        "all_store_docs": bool(all_store_docs),
        "neg_books": list(neg_books) if neg_books else None,
        "split_rule": "per-type rounded 70/30 (test when counter % 10 in {0,3,7})",
        "counts": {
            "total": len(items),
            "positives": sum(1 for x in items if not x["negative"]),
            "negatives": sum(1 for x in items if x["negative"]),
            "by_type": dict(Counter(x["type"] for x in items)),
            "by_split": dict(Counter(x["split"] for x in items)),
            "by_split_negative": {f"{s}|neg={neg}": c for (s, neg), c in
                                  Counter((x["split"], x["negative"]) for x in items).items()},
        },
        "fields": {
            "query": "text sent to retrieval",
            "doc_id": "indexed store doc id (0..3) for positives",
            "doc_title": "expected source book",
            "answer_keywords": "keywords that must appear in the returned quote",
            "answer_span": "source sentence containing the answer (positives)",
            "negative": "true if the index should abstain",
        },
        "notes": "Automatically generated; no hand-authored queries. Dev/test split stratified by type; "
                 "negatives include unindexed-book sentences and absent-term questions.",
    }
    out = {"meta": meta, "items": items}
    path = Path(out_path) if out_path else (ROOT / "qa_set.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path}: {len(items)} items")
    print(json.dumps(meta["counts"], indent=1))
    print("--- sample items ---")
    seen_types = set()
    for it in items:
        if it["type"] in seen_types:
            continue
        seen_types.add(it["type"])
        print(it["type"], "|", it["split"], "|", it["query"][:100], "| kw:", it.get("answer_keywords"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the BioBrain extractive QA benchmark")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(ROOT / "qa_set.json"))
    ap.add_argument("--name", default="biobrain_extractive_qa_v1")
    ap.add_argument("--book-ids", default="", help="comma-separated stream book ids for unseen-book QA")
    ap.add_argument("--store", default=str(DEFAULT_STORE), help="episodic store to build QA over")
    ap.add_argument("--all-store-docs", action="store_true", help="index every store doc (10x QA)")
    ap.add_argument("--neg-books", default="", help="comma-separated book ids for negatives")
    ap.add_argument("--entity-per-doc", type=int, default=10)
    ap.add_argument("--cloze-per-doc", type=int, default=10)
    args = ap.parse_args()
    bids = [x.strip() for x in args.book_ids.split(",") if x.strip()] or None
    negs = [x.strip() for x in args.neg_books.split(",") if x.strip()] or None
    build(args.seed, args.out, args.name, book_ids=bids, store_path=args.store,
          all_store_docs=args.all_store_docs, neg_books=negs,
          entity_per_doc=args.entity_per_doc, cloze_per_doc=args.cloze_per_doc)
