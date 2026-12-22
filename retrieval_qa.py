"""Standalone extractive retrieval/QA over stored BioBrain books.

No transformer or GPU is required for lexical search: only the document
metadata embedded in an episodic memory store (or passed directly) and the
plain-text book files under ``corpus_v2/stream/pg*.txt``.  If a loaded
``OwnBrain`` is supplied, its SDR-memory document hits add a small hybrid
ranking bonus.

CLI:
    python3.13 retrieval_qa.py "Who wrote Bleak House?"
    python3.13 retrieval_qa.py --json "Esther Summerson"
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_STORE = ROOT / "cortex_v2" / "episodic_memory_16k_compressed.pt"
DEFAULT_STREAM_DIR = ROOT / "corpus_v2" / "stream"

STOPWORDS = set("""a an the and or but if of in on at to for with about from by as is are was were be been being
do does did can could would should will shall may might must i you he she it we they his her their our your my me
this that these those there here what who whom whose which when where why how tell please explain describe give
book books text passage passages story stories say says said
character characters called named person people
mentions mention featuring features feature contains containing includes including appears appear appeared""".split())
AUTHOR_WORDS = {"wrote", "write", "written", "authored", "author", "authors", "writer", "novel", "novelist",
                "translated", "translate", "translator", "translation",
                "created", "create", "creator", "penned"}
_SENT_RE = re.compile(r"[^.!?\n][^.!?]{20,360}[.!?]")
_WORD_RE = re.compile(r"[a-z0-9']+")


def _clean_text(text: str) -> str:
    return (text or "").replace("\u2019", "'").replace("\u2018", "'") \
        .replace("\u201c", '"').replace("\u201d", '"')


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("'s"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


# Normalize the stopword / intent sets through the same stemmer used by queries.
STOPWORDS |= {_stem(w) for w in list(STOPWORDS)}
AUTHOR_WORDS |= {_stem(w) for w in list(AUTHOR_WORDS)}


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in _WORD_RE.findall(_clean_text(text).lower())]


_AUTHOR_Q_RE = re.compile(
    r"^\s*(who|whom|which|what|name)\b[^.?!]{0,60}\b(wrote|write|written|author\w*|writer|novelist|"
    r"created|create|creator|penned|translat\w*)\b"
    r"|\b(written|authored|translated|created|penned)\s+by\b"
    r"|\b(author|writer|translator)\s+(of|for)\b", re.I)


def query_terms(query: str) -> tuple[list[str], bool]:
    raw = tokenize(query)
    author_q = bool(_AUTHOR_Q_RE.search(query))
    terms = []
    for w in raw:
        if len(w) <= 1 or w in STOPWORDS:
            continue
        if author_q and w in AUTHOR_WORDS:
            continue
        if w not in terms:
            terms.append(w)
    if not terms:
        terms = [w for w in raw if len(w) > 1 and w not in STOPWORDS]
    return terms, author_q


def load_docs_from_store(path: str | Path = DEFAULT_STORE) -> dict:
    """Read document provenance metadata from an episodic store on CPU."""
    try:
        import torch
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as e:
        raise RuntimeError(f"could not read store {path}: {e}") from e
    meta = ck.get("meta") or {}
    return dict(meta.get("docs") or {})


class QuoteIndex:
    """Extractive sentence/header index over stored book provenance."""

    def __init__(self, docs: dict, stream_dir: str | Path = DEFAULT_STREAM_DIR,
                 k1: float = 1.2, b: float = 0.75,
                 min_coverage: float = 0.6, min_score: float = 1.0):
        self.docs = {str(k): v for k, v in (docs or {}).items()}
        self.stream_dir = Path(stream_dir)
        self.k1 = float(k1)
        self.b = float(b)
        self.min_coverage = float(min_coverage)
        self.min_score = float(min_score)
        self.snippets: list[dict] = []
        self.df: dict[str, int] = {}
        self.avgdl = 1.0
        self._build()

    @classmethod
    def from_store(cls, store: str | Path = DEFAULT_STORE,
                   stream_dir: str | Path = DEFAULT_STREAM_DIR, **kw) -> "QuoteIndex":
        return cls(load_docs_from_store(store), stream_dir=stream_dir, **kw)

    @classmethod
    def from_brain(cls, brain, stream_dir: str | Path = DEFAULT_STREAM_DIR, **kw) -> "QuoteIndex":
        return cls(brain.docs, stream_dir=stream_dir, **kw)

    # ---------- indexing ----------
    def _load_doc_text(self, doc_id: str, info: dict) -> str:
        bid = str(info.get("id") or "").replace("pg", "")
        if bid:
            p = self.stream_dir / f"pg{bid}.txt"
            if p.exists():
                return p.read_text(encoding="utf-8", errors="ignore")
            raw = ROOT / "data" / "gutenberg_raw" / f"pg{bid}.txt"
            if raw.exists():
                try:
                    from corpus_v2 import clean_book
                    text, _title, _marked = clean_book(raw.read_text(encoding="utf-8", errors="ignore"))
                    if text:
                        return text
                except Exception:
                    try:
                        return raw.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        pass
        return str(info.get("text") or "")

    @staticmethod
    def _header_snippet(text: str) -> str:
        lines = [ln.strip() for ln in text[:1000].splitlines() if ln.strip()]
        kept, total = [], 0
        for ln in lines:
            low = ln.lower()
            if low.startswith(("produced by", "transcriber", "project gutenberg", "credits",
                               "language:", "online distributed", "[illustration")):
                continue
            if low.startswith(("contents", "chapter", "preface", "table of contents")):
                break
            kept.append(ln)
            total += len(ln) + 1
            if total >= 320:
                break
        if not kept:
            return ""
        return re.sub(r"\s+", " ", " ".join(kept))[:320]

    def _add_snippet(self, doc_id: str, info: dict, kind: str, text: str):
        toks = tokenize(text)
        if not toks:
            return
        counts = Counter(toks)
        self.snippets.append({
            "doc_id": str(doc_id), "title": str(info.get("title") or f"doc {doc_id}"),
            "source": info.get("source"), "id": info.get("id"), "url": info.get("url"),
            "kind": kind, "quote": text, "counts": counts, "length": len(toks),
            "tokens": set(counts), "title_tokens": set(tokenize(str(info.get("title") or ""))),
        })

    def _build(self):
        for doc_id, info in self.docs.items():
            text = _clean_text(self._load_doc_text(doc_id, info))
            head = self._header_snippet(text)
            if head:
                self._add_snippet(doc_id, info, "header", head)
            seen = {head.lower()} if head else set()
            for m in _SENT_RE.finditer(text):
                sent = re.sub(r"\s+", " ", m.group(0)).strip()
                low = sent.lower()
                if any(x in low for x in ("project gutenberg", "produced by", "proofreading",
                                          "transcriber", "copyright", "***")):
                    continue
                if 25 <= len(sent) <= 360 and low not in seen:
                    seen.add(low)
                    self._add_snippet(doc_id, info, "sentence", sent)
        # document frequencies across snippets (not documents) for BM25
        for s in self.snippets:
            for t in s["tokens"]:
                self.df[t] = self.df.get(t, 0) + 1
        n = max(1, len(self.snippets))
        self.avgdl = sum(s["length"] for s in self.snippets) / n
        self.doc_vocab: dict[str, set] = {}
        for s in self.snippets:
            self.doc_vocab.setdefault(s["doc_id"], set()).update(s["tokens"])

    # ---------- hybrid memory signal ----------
    @staticmethod
    def _memory_doc_scores(brain, query: str, k: int = 4) -> dict[str, float]:
        if brain is None:
            return {}
        try:
            hits = brain.retrieve_sources(query, k=k)
        except Exception:
            return {}
        out = {}
        for h in hits:
            did = h.get("doc_id")
            if did is None and h.get("title"):
                for d, info in brain.docs.items():
                    if str(info.get("title", "")).lower() == str(h["title"]).lower():
                        did = d
                        break
            if did is None:
                continue
            sim = float(h.get("best_sim") or 0.0)
            out[str(did)] = max(out.get(str(did), 0.0), sim)
        return out

    # ---------- search ----------
    def _score_snippet(self, s, terms, author_q, mem, memory_weight):
        qset = set(terms)
        hits = [t for t in terms if t in s["counts"]]
        if not hits:
            return None
        n = len(self.snippets)
        lex = 0.0
        for t in hits:
            df = self.df.get(t, 0)
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            tf = s["counts"][t]
            denom = tf + self.k1 * (1.0 - self.b + self.b * s["length"] / max(self.avgdl, 1e-9))
            lex += idf * tf * (self.k1 + 1.0) / denom
        coverage = len(hits) / len(qset)
        title_hits = len(qset & s["title_tokens"])
        bonus = 0.0
        if s["kind"] == "header":
            bonus += 1.5 * title_hits
            if author_q and title_hits:
                bonus += 8.0
            elif author_q and coverage > 0:
                bonus += 1.5
        elif title_hits:
            bonus += 0.25 * title_hits
        mem_sim = mem.get(s["doc_id"], 0.0)
        mem_bonus = memory_weight * max(0.0, mem_sim - 0.5) * 2.0
        return {
            "doc_id": s["doc_id"], "title": s["title"], "source": s["source"],
            "id": s["id"], "url": s["url"], "kind": s["kind"], "quote": s["quote"],
            "score": round(lex + bonus + mem_bonus, 4), "lexical": round(lex, 4),
            "memory_sim": round(mem_sim, 4), "memory_bonus": round(mem_bonus, 4),
            "coverage": round(coverage, 3),
        }

    def search(self, query: str, k: int = 3, brain=None, use_memory: bool = True,
               memory_weight: float = 0.35, min_coverage: float | None = None,
               min_score: float | None = None) -> list[dict]:
        terms, author_q = query_terms(query)
        if not terms or not self.snippets:
            return []
        min_cov = self.min_coverage if min_coverage is None else float(min_coverage)
        min_scr = self.min_score if min_score is None else float(min_score)
        mem = self._memory_doc_scores(brain, query) if (use_memory and brain is not None) else {}
        results = []
        for s in self.snippets:
            r = self._score_snippet(s, terms, author_q, mem, memory_weight)
            if r is None:
                continue
            r["confident"] = bool(r["coverage"] >= min_cov and r["score"] >= min_scr)
            results.append(r)
        results.sort(key=lambda r: (-r["score"], r["kind"] != "header"))

        # Author/translator intent routes to the title-page header of the best-supported book
        # using document-level IDF-weighted term coverage (paraphrases rarely fit one sentence).
        if author_q and results:
            qset = set(terms)
            n = len(self.snippets)
            idf = {}
            for t in qset:
                df = self.df.get(t, 0)
                idf[t] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            idf_all = sum(idf.values()) or 1.0
            doc_best = None
            for did, vocab in self.doc_vocab.items():
                matched = [t for t in qset if t in vocab]
                if not matched:
                    continue
                wcov = sum(idf[t] for t in matched) / idf_all
                doc_lex = max((r["lexical"] for r in results if r["doc_id"] == did), default=0.0)
                key = (round(wcov, 4), doc_lex)
                if doc_best is None or key > doc_best[0]:
                    doc_best = (key, did, wcov)
            if doc_best is not None:
                _, top_doc, doc_wcov = doc_best
                if doc_wcov >= min_cov:
                    header = next((s for s in self.snippets
                                   if s["doc_id"] == top_doc and s["kind"] == "header"), None)
                    if header is not None:
                        hr = self._score_snippet(header, terms, author_q, mem, memory_weight)
                        top_doc_result = next((r for r in results if r["doc_id"] == top_doc), None)
                        base_score = top_doc_result["score"] if top_doc_result else 0.0
                        if hr is None:
                            hr = {
                                "doc_id": header["doc_id"], "title": header["title"],
                                "source": header["source"], "id": header["id"], "url": header["url"],
                                "kind": "header", "quote": header["quote"],
                                "score": round(base_score + 8.0, 4), "lexical": 0.0,
                                "memory_sim": round(mem.get(top_doc, 0.0), 4),
                                "memory_bonus": round(memory_weight * max(0.0, mem.get(top_doc, 0.0) - 0.5) * 2.0, 4),
                                "coverage": round(doc_wcov, 3),
                            }
                        else:
                            hr["score"] = round(max(hr["score"], base_score + 8.0), 4)
                            hr["coverage"] = round(max(hr["coverage"], doc_wcov), 3)
                        hr["confident"] = bool(hr["coverage"] >= min_cov and hr["score"] >= min_scr)
                        results = [hr] + [r for r in results
                                          if not (r["doc_id"] == top_doc and r["kind"] == "header")]

        out, seen = [], set()
        for r in results:
            key = (r["doc_id"], r["quote"].lower())
            if key in seen:
                continue
            seen.add(key)
            out.append(r)
            if len(out) >= int(k):
                break
        return out

    def answer(self, query: str, k: int = 3, **kw) -> dict:
        hits = self.search(query, k=k, **kw)
        top = hits[0] if hits else None
        return {"answered": bool(top and top.get("confident")), "top": top, "results": hits}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extractive retrieval/QA over stored books")
    ap.add_argument("query", nargs="+", help="question or keywords")
    ap.add_argument("--store", default=str(DEFAULT_STORE))
    ap.add_argument("--stream-dir", default=str(DEFAULT_STREAM_DIR))
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--min-coverage", type=float, default=0.6)
    ap.add_argument("--min-score", type=float, default=1.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    query = " ".join(args.query)
    idx = QuoteIndex.from_store(args.store, stream_dir=args.stream_dir,
                                min_coverage=args.min_coverage, min_score=args.min_score)
    res = idx.answer(query, k=args.k, use_memory=False)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["answered"] or not res["results"] else 1
    hits = res["results"]
    if not hits:
        print("no passage in the stored books matched that query.")
        return 1
    if res["answered"]:
        top = res["top"]
        print(f"[answer] {top['title']} | score {top['score']} | coverage {top['coverage']} | "
              f"{top['source']} · {top['url']}")
        print(f"\"{top['quote']}\"")
    else:
        top = hits[0]
        print(f"[abstain] no confident passage (best: {top['title']} | score {top['score']} | "
              f"coverage {top['coverage']})")
        print(f"  closest: \"{top['quote'][:200]}\"")
    if len(hits) > 1:
        print("other matches:")
        for h in hits[1:]:
            print(f"  - {h['title']} ({h['score']}, cov {h['coverage']}): {h['quote'][:140]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
