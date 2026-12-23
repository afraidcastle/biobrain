"""leakage_audit.py — sub-16-token / same-work / boilerplate leakage hardening.

Card t_4f43a17d (read-only benchmark audit). Verifies frozen suites are never
mutated; never reads v2 task targets (switches targets off for v2). Checks:

  1. Word-level normalised 8/12/16-gram shingle overlap of v1 and v2 books against
     corpus_v2 train/val/stream text (two variants: whitespace-normalised words and
     punctuation-stripped alnum words).
  2. BPE-16k token-level 8/12/16-shingle overlap against corpus_v2 v2_16k token bins.
  3. Task-level answer-leak risk for v1 (cloze_open/mc/paraphrase share sentences):
     does any corpus_v2-overlapping shingle cover the gold answer position?
  4. Same-work / author / translation duplication via Gutenberg metadata (title,
     author, translator) normalisation and per-book near-duplicate text check
     (exact shared 8-gram shingles, Jaccard, longest shared word run).
  5. Boilerplate / quotation / epigraph checks on raw Gutenberg front/back matter.

Usage: python3.13 leakage_audit.py [--out leakage_audit_results.json]
Writes a JSON report only; frozen task files are opened read-only.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import general_semantics as gs  # noqa: E402

FROZEN = {
    "general_semantics_tasks.jsonl": "d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c",
    "general_semantics_v2_tasks.jsonl": "f90ccbeafe84a0bcf84dfb39ed7e2c2cf07adb7ff9491d4ba080e187fa1c9e25",
}
V1_DIR = ROOT / "data" / "general_semantics_books"
V2_DIR = ROOT / "data" / "general_semantics_books_v2"
RAW_DIR = ROOT / "data" / "gutenberg_raw"
CORPUS = ROOT / "corpus_v2"
NS = (8, 12, 16)
BASE = np.uint64(0x9E3779B185EBCA87)


def sha_check():
    out = {}
    for name, exp in FROZEN.items():
        got = gs.sha256_file(ROOT / name)
        out[name] = {"expected": exp, "actual": got, "ok": got == exp}
    return out


def strip_gutenberg_markers(raw: str) -> str:
    """Return text between START/END markers when present (case-insensitive)."""
    m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I | re.S)
    if m:
        body = raw[m.end():]
        m2 = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", body, re.I)
        return body[:m2.start()] if m2 else body
    return raw


def front_and_back_matter(raw: str):
    m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I | re.S)
    m2 = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", raw, re.I)
    head = raw[:m.start()] if m else ""
    tail = raw[m2.start():] if m2 else ""
    body = raw[m.end():m2.start()] if (m and m2) else (raw[m.end():] if m else raw)
    return head, body, tail


WORD_WS_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
WORD_ALNUM_RE = re.compile(r"[a-z0-9]+")


def tokens_ws(text: str):
    """Whitespace-normalised lowercase word tokens (internal apostrophes kept)."""
    t = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    t = re.sub(r"\s+", " ", t)
    return WORD_WS_RE.findall(t)


def tokens_alnum(text: str):
    """Punctuation-stripped lowercase alnum tokens (splits hyphens/apostrophes)."""
    t = unicodedata.normalize("NFKC", text).casefold()
    return WORD_ALNUM_RE.findall(t)


def tokens_for(text: str, variant: str):
    return tokens_ws(text) if variant == "ws" else tokens_alnum(text)


def assign_ids(tok_lists, dict_shared=None):
    """Map word tokens to uint32 ids using a shared dict; returns (arrays, vocab)."""
    w2i = dict_shared if dict_shared is not None else {}
    arrs = []
    for toks in tok_lists:
        ids = np.empty(len(toks), dtype=np.uint32)
        get = w2i.get
        n = len(w2i)
        for j, w in enumerate(toks):
            v = get(w)
            if v is None:
                v = n
                w2i[w] = v
                n += 1
            ids[j] = v
        arrs.append(ids)
    return arrs, w2i


def rolling_hashes(ids: np.ndarray, n: int, base=BASE) -> np.ndarray:
    """Deterministic 64-bit polynomial rolling hashes of n-grams (vectorised)."""
    if len(ids) < n:
        return np.empty(0, dtype=np.uint64)
    x = np.asarray(ids, dtype=np.uint64) + np.uint64(1)
    L = len(x) - n + 1
    h = np.zeros(L, dtype=np.uint64)
    for j in range(n):
        h = h * base + x[j:j + L]
        h ^= (h >> np.uint64(29))
    return h


def hash_member_count(queries: np.ndarray, sorted_ref: np.ndarray):
    """Count/flag query hashes present in a sorted uint64 reference array."""
    if len(queries) == 0 or len(sorted_ref) == 0:
        return np.zeros(len(queries), dtype=bool)
    idx = np.searchsorted(sorted_ref, queries)
    ok = idx < len(sorted_ref)
    out = np.zeros(len(queries), dtype=bool)
    out[ok] = sorted_ref[idx[ok]] == queries[ok]
    return out


def ngrams_from_file(path, variant, n, chunk_chars=None):
    """Stream-tokenise a text file and return uint32 ids + vocab-free list? We need
    a shared vocab, so this helper is not used for corpus; see build_word_streams."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    return tokens_for(text, variant)


def _text_to_ids_chunked(text, variant, w2i, chunk_chars=400_000):
    """Tokenise a long text in whitespace-aligned chunks and map to uint32 ids.

    Avoids materialising tens of millions of Python strings at once (lower RAM,
    better cache behaviour) while using the same normalisation as tokens_for().
    """
    parts = []
    n = len(text)
    i = 0
    while i < n:
        j = min(n, i + chunk_chars)
        if j < n:
            # extend to next whitespace so tokens are not split across chunks
            k = j
            while k < n and not text[k].isspace():
                k += 1
            j = k
        chunk = text[i:j]
        toks = tokens_for(chunk, variant)
        if toks:
            ids = np.empty(len(toks), dtype=np.uint32)
            get = w2i.get
            nxt = len(w2i)
            for q, w in enumerate(toks):
                v = get(w)
                if v is None:
                    v = nxt
                    w2i[w] = v
                    nxt += 1
                ids[q] = v
            parts.append(ids)
        i = j
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.uint32)


def build_word_ids_for_corpus(variant, w2i=None):
    """Tokenise corpus_v2 train/val/stream texts with one shared vocab dict."""
    w2i = w2i if w2i is not None else {}
    files = [("train", [CORPUS / "train.txt"]),
             ("val", [CORPUS / "val.txt"]),
             ("stream", sorted((CORPUS / "stream").glob("*.txt")))]
    out = {}
    for split, paths in files:
        parts = []
        for p in paths:
            text = p.read_text(encoding="utf-8", errors="ignore")
            parts.append(_text_to_ids_chunked(text, variant, w2i))
            del text
        out[split] = np.concatenate(parts) if parts else np.empty(0, dtype=np.uint32)
    return out, w2i


def id_to_word(w2i):
    inv = {}
    for w, i in w2i.items():
        inv.setdefault(int(i), w)
    return inv


def load_v1_tasks():
    meta = json.loads((ROOT / "general_semantics_tasks.meta.json").read_text(encoding="utf-8"))
    tasks = [json.loads(l) for l in (ROOT / "general_semantics_tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return tasks, meta


def book_texts():
    """Return dict book_key -> {raw, clean, ids} for v1 and v2 books."""
    out = {}
    for suite, d, ids_list in (("v1", V1_DIR, (24, 82, 121, 144, 62, 165)),
                               ("v2", V2_DIR, (77, 222, 269, 166, 95, 326, 130, 168, 365, 1122, 383, 790))):
        for bid in ids_list:
            rawp = d / f"pg{bid}.raw.txt"
            cleanp = d / f"pg{bid}.clean.txt"
            idsp = d / f"pg{bid}.ids.npy"
            if not rawp.exists():
                continue
            raw = rawp.read_text(encoding="utf-8", errors="ignore")
            clean = cleanp.read_text(encoding="utf-8", errors="ignore") if cleanp.exists() else strip_gutenberg_markers(raw)
            ids = np.load(idsp) if idsp.exists() else np.asarray(gs.encode(clean), dtype=np.uint16)
            out[f"{suite}:pg{bid}"] = {"suite": suite, "bid": bid, "book": f"pg{bid}",
                                       "raw": raw, "clean": clean, "ids": ids.astype(np.uint16)}
    return out


def shingle_overlap_word_audit(books, tasks, out):
    """Word-normalised shingle overlap vs corpus_v2 train/val/stream (both variants)."""
    v1_tasks = [t for t in tasks if t["family"] == "cloze_open"]
    res = {}
    for variant in ("ws", "alnum"):
        t0 = time.time()
        print(f"[leak] word variant={variant}: tokenising corpus ...", flush=True)
        corpus_ids, w2i = build_word_ids_for_corpus(variant)
        inv = id_to_word(w2i)
        # book token ids using shared vocab
        book_keys = sorted(books)
        book_toks = {k: tokens_for(books[k]["clean"], variant) for k in book_keys}
        book_ids, w2i = assign_ids([book_toks[k] for k in book_keys], w2i)
        book_ids = {k: a for k, a in zip(book_keys, book_ids)}
        # v1 task sentences (shared across open/mc/paraphrase items)
        task_items = {}
        for t in v1_tasks:
            task_items[t["id"]] = {
                "id": t["id"], "book": t["book"], "gold": t["meta"]["target_word"],
                "words": tokens_for(t["meta"]["sentence"], variant),
                "prompt_words_tail": tokens_for(t["prompt"], variant)[-32:],
                "sentence": t["meta"]["sentence"],
                "pid": len(gs.encode(t["prompt"])),
                "aid": int(t["answer_tokens"]),
            }
        variant_res = {"variants": {}, "seconds": None}
        for n in NS:
            t1 = time.time()
            corpus_sorted = {}
            for split in ("train", "val", "stream"):
                arr = rolling_hashes(corpus_ids[split], n)
                arr.sort()
                corpus_sorted[split] = arr
            # book stats
            book_stats = {}
            for k in book_keys:
                q = rolling_hashes(book_ids[k], n)
                row = {"n_shingles": int(len(q)), "matched": {}, "rates": {}}
                for split in ("train", "val", "stream"):
                    m = hash_member_count(q, corpus_sorted[split])
                    cnt = int(m.sum())
                    row["matched"][split] = cnt
                    row["rates"][split] = round(cnt / max(len(q), 1), 6)
                row["matched_any"] = int(max(row["matched"].values()))
                row["rate_any"] = round(max(row["rates"].values()), 6)
                # sample matched snippet (decode words from book tokens)
                m_any = np.zeros(len(q), dtype=bool)
                for split in ("train", "val", "stream"):
                    m_any |= hash_member_count(q, corpus_sorted[split])
                pos = np.flatnonzero(m_any)[:3]
                toks = book_toks[k]
                row["examples"] = [" ".join(toks[int(p):int(p) + n]) for p in pos]
                book_stats[k] = row
            # task-level sentence overlap & gold-covering overlap
            task_hits = []
            task_gold_hits = []
            task_prompt_hits = []
            for tid, it in task_items.items():
                toks = it["words"]
                if len(toks) < n:
                    continue
                q = rolling_hashes(np.asarray([w2i.get(w, 0) for w in toks], dtype=np.uint32), n)
                m_any = np.zeros(len(q), dtype=bool)
                for split in ("train", "val", "stream"):
                    m_any |= hash_member_count(q, corpus_sorted[split])
                if m_any.any():
                    task_hits.append(tid)
                    # gold positions (all occurrences equal to gold)
                    gpos = [i for i, w in enumerate(toks) if w == it["gold"]]
                    covers = any((int(p) <= gp < int(p) + n) for p in np.flatnonzero(m_any) for gp in gpos)
                    if covers:
                        task_gold_hits.append(tid)
                # prompt tail shingle
                pt = it["prompt_words_tail"][-n:]
                if len(pt) == n:
                    h = int(rolling_hashes(np.asarray([w2i.get(w, 0) for w in pt], dtype=np.uint32), n)[0])
                    for split in ("train", "val", "stream"):
                        if len(corpus_sorted[split]) and np.searchsorted(corpus_sorted[split], h) < len(corpus_sorted[split]):
                            idx = int(np.searchsorted(corpus_sorted[split], h))
                            if idx < len(corpus_sorted[split]) and int(corpus_sorted[split][idx]) == h:
                                task_prompt_hits.append(tid)
                                break
            worst = sorted(book_stats.items(), key=lambda kv: -kv[1]["rate_any"])[:6]
            variant_res["variants"][str(n)] = {
                "book_shingles": {k: {"n": v["n_shingles"], "matched_any": v["matched_any"],
                                      "rates": v["rates"], "examples": v["examples"]}
                                  for k, v in book_stats.items()},
                "worst_books": [{"book": k, "rate_any": v["rate_any"],
                                 "matched_any": v["matched_any"], "n": v["n_shingles"]} for k, v in worst],
                "task_sentence_hits": len(task_hits),
                "task_sentence_hit_ids": task_hits[:40],
                "task_gold_covering_hits": len(task_gold_hits),
                "task_gold_covering_ids": task_gold_hits[:40],
                "task_prompt_tail_hits": len(set(task_prompt_hits)),
                "total_book_shingles": int(sum(v["n_shingles"] for v in book_stats.values())),
                "total_matched_any": int(sum(v["matched_any"] for v in book_stats.values())),
                "overall_book_rate_any": round(sum(v["matched_any"] for v in book_stats.values()) /
                                               max(sum(v["n_shingles"] for v in book_stats.values()), 1), 6),
                "seconds": round(time.time() - t1, 1),
            }
            print(f"[leak] word {variant} n={n}: overall_rate={variant_res['variants'][str(n)]['overall_book_rate_any']} "
                  f"task_hits={len(task_hits)} gold_hits={len(task_gold_hits)} ({time.time()-t1:.1f}s)", flush=True)
            del corpus_sorted
        variant_res["seconds"] = round(time.time() - t0, 1)
        res[variant] = variant_res
        del corpus_ids, w2i, book_ids
    out["word_shingles_corpus_v2"] = res


def shingle_overlap_bpe_audit(books, tasks, out):
    """BPE-16k token-level 8/12/16 shingle overlap vs v2_16k train/val/stream bins."""
    t0 = time.time()
    bin_dir = CORPUS / "v2_16k"
    corpus_bins = {
        "train": np.memmap(bin_dir / "train.bin", dtype=np.uint16, mode="r"),
        "val": np.memmap(bin_dir / "val.bin", dtype=np.uint16, mode="r"),
        "stream": [np.memmap(p, dtype=np.uint16, mode="r") for p in sorted((bin_dir / "stream").glob("*.bin"))],
    }
    v1_open = [t for t in tasks if t["family"] == "cloze_open"]
    res = {"variants": {}}
    for n in NS:
        t1 = time.time()
        sorted_refs = {}
        arr = rolling_hashes(np.asarray(corpus_bins["train"], dtype=np.uint16), n)
        arr.sort(); sorted_refs["train"] = arr
        arr = rolling_hashes(np.asarray(corpus_bins["val"], dtype=np.uint16), n)
        arr.sort(); sorted_refs["val"] = arr
        arr = rolling_hashes(np.concatenate([np.asarray(b) for b in corpus_bins["stream"]]), n)
        arr.sort(); sorted_refs["stream"] = arr
        book_stats = {}
        for k, b in books.items():
            q = rolling_hashes(b["ids"], n)
            row = {"n_shingles": int(len(q)), "matched": {}}
            for split in ("train", "val", "stream"):
                m = hash_member_count(q, sorted_refs[split])
                row["matched"][split] = int(m.sum())
            row["matched_any"] = int(max(row["matched"].values()))
            row["rate_any"] = round(row["matched_any"] / max(len(q), 1), 6)
            book_stats[k] = row
        # task-level (v1 cloze_open item sentences)
        task_hits, task_gold_hits, task_prompt_hits = [], [], []
        for t in v1_open:
            sent = t["meta"]["sentence"]
            pid = gs.encode(t["prompt"]); aid = gs.encode(t["answer"])
            sids = np.asarray(gs.encode(sent), dtype=np.uint16)
            if len(sids) < n:
                continue
            # locate pid+aid in sentence token ids (should be contiguous from 0 or after prepended prev sentence)
            full = np.asarray(pid + aid, dtype=np.uint16)
            starts = []
            # find subsequence full in sids (simple scan of first token positions)
            if len(full) <= len(sids):
                for st in np.flatnonzero(sids == full[0]):
                    if int(st) + len(full) <= len(sids) and np.array_equal(sids[st:st + len(full)], full):
                        starts.append(int(st)); break
            gold_pos = set()
            if starts:
                st = starts[0]
                gold_pos = set(range(st + len(pid), st + len(pid) + len(aid)))
            q = rolling_hashes(sids, n)
            m_any = np.zeros(len(q), dtype=bool)
            for split in ("train", "val", "stream"):
                m_any |= hash_member_count(q, sorted_refs[split])
            if m_any.any():
                task_hits.append(t["id"])
                if gold_pos and any(any(int(p) <= gp < int(p) + n for gp in gold_pos) for p in np.flatnonzero(m_any)):
                    task_gold_hits.append(t["id"])
            # prompt tail
            pt = np.asarray(pid[-n:], dtype=np.uint16)
            if len(pt) == n:
                h = int(rolling_hashes(pt, n)[0])
                for split in ("train", "val", "stream"):
                    sr = sorted_refs[split]
                    idx = int(np.searchsorted(sr, h))
                    if idx < len(sr) and int(sr[idx]) == h:
                        task_prompt_hits.append(t["id"]); break
        worst = sorted(book_stats.items(), key=lambda kv: -kv[1]["rate_any"])[:6]
        total_s = sum(v["n_shingles"] for v in book_stats.values())
        total_m = sum(v["matched_any"] for v in book_stats.values())
        res["variants"][str(n)] = {
            "book_shingles": book_stats,
            "worst_books": [{"book": k, "rate_any": v["rate_any"], "matched_any": v["matched_any"],
                             "n": v["n_shingles"]} for k, v in worst],
            "task_sentence_hits": len(task_hits), "task_sentence_hit_ids": task_hits[:40],
            "task_gold_covering_hits": len(task_gold_hits), "task_gold_covering_ids": task_gold_hits[:40],
            "task_prompt_tail_hits": len(set(task_prompt_hits)),
            "total_book_shingles": int(total_s), "total_matched_any": int(total_m),
            "overall_book_rate_any": round(total_m / max(total_s, 1), 6),
            "seconds": round(time.time() - t1, 1),
        }
        print(f"[leak] bpe n={n}: overall_rate={res['variants'][str(n)]['overall_book_rate_any']} "
              f"task_hits={len(task_hits)} gold_hits={len(task_gold_hits)} ({time.time()-t1:.1f}s)", flush=True)
        del sorted_refs
    res["seconds"] = round(time.time() - t0, 1)
    out["bpe_shingles_corpus_v2"] = res


def parse_gutenberg_meta(raw: str):
    head = raw[:12000]
    title = author = translator = ""
    mt = re.search(r"(?im)^\s*Title:\s*(.+?)\s*$", head)
    ma = re.search(r"(?im)^\s*Author:\s*(.+?)\s*$", head)
    mtr = re.search(r"(?im)^\s*Translator:\s*(.+?)\s*$", head)
    if mt: title = mt.group(1)
    if ma: author = ma.group(1)
    if mtr: translator = mtr.group(1)
    return title.strip(), author.strip(), translator.strip()


def norm_title(t: str):
    t = unicodedata.normalize("NFKC", t or "").casefold()
    t = re.sub(r"\[[^\]]*\]", " ", t)
    main = re.split(r"[:;]", t)[0]
    main = re.sub(r"\([^)]*\)", " ", main)
    toks = re.findall(r"[a-z0-9]+", main)
    full = re.findall(r"[a-z0-9]+", t)
    while toks and toks[0] in ("the", "a", "an"):
        toks = toks[1:]
    return {"main_tokens": toks, "full_tokens": full,
            "main": " ".join(toks), "full": " ".join(full)}


def norm_author(a: str):
    a = unicodedata.normalize("NFKC", a or "").casefold()
    a = re.sub(r"\d{4}\??-\d{4}|\b\d{4}\b", " ", a)
    parts = re.split(r";", a)
    surnames = set()
    for p in parts:
        p = re.sub(r"\[[^\]]*\]", " ", p)
        p = re.sub(r"\([^)]*\)", " ", p)
        if "," in p:
            # Gutenberg style "Surname, Given": take surname before first comma
            first = p.split(",")[0]
            toks = re.findall(r"[a-z]+", first)
            if toks:
                surnames.add(toks[0])
        else:
            # natural order "William Shakespeare": take last token as surname
            toks = re.findall(r"[a-z]+", p)
            toks = [t for t in toks if t not in ("the", "a", "an", "sir", "mr", "mrs", "dr")]
            if toks:
                surnames.add(toks[-1])
    return surnames


def token_jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def meta_and_dup_audit(books, out):
    """Same-work/author/translation metadata + exact 8-gram near-dup vs all raw books."""
    t0 = time.time()
    # corpus raw metadata: all data/gutenberg_raw files (269)
    raw_books = {}
    for p in sorted(RAW_DIR.glob("pg*.txt")):
        m = re.match(r"pg(\d+)\.txt$", p.name)
        if not m:
            continue
        bid = int(m.group(1))
        raw = p.read_text(encoding="utf-8", errors="ignore")
        title, author, translator = parse_gutenberg_meta(raw)
        raw_books[bid] = {"id": bid, "title": title, "author": author, "translator": translator,
                          "raw": raw, "path": str(p)}
    corpus_meta = json.loads((CORPUS / "meta.json").read_text(encoding="utf-8"))
    corpus_ids = set()
    for split in ("train_ids", "val_ids", "stream_ids"):
        corpus_ids.update(int(x) for x in corpus_meta.get(split, []))
    # test books
    test_meta = {}
    for k, b in books.items():
        bid = b["bid"]
        title, author, translator = parse_gutenberg_meta(b["raw"])
        if not title:
            # fall back to suite meta
            if b["suite"] == "v2":
                m2 = json.loads((ROOT / "general_semantics_v2_tasks.meta.json").read_text(encoding="utf-8"))
                for bb in m2.get("books", []):
                    if int(bb.get("id", -1)) == bid:
                        title = bb.get("title", ""); author = bb.get("author", "")
                        break
            if not title:
                m1 = json.loads((ROOT / "general_semantics_tasks.meta.json").read_text(encoding="utf-8"))
                for bb in m1.get("books", []):
                    if int(bb.get("id", -1)) == bid:
                        title = bb.get("title", ""); author = bb.get("author", "")
                        break
        test_meta[k] = {"id": bid, "suite": b["suite"], "book": b["book"],
                        "title": title, "author": author, "translator": translator}
    meta_hits = []
    for k, tm in test_meta.items():
        nt = norm_title(tm["title"])
        na = norm_author(tm["author"])
        for bid, rb in raw_books.items():
            if bid == tm["id"]:
                continue
            rt = norm_title(rb["title"])
            ra = norm_author(rb["author"])
            title_exact = bool(nt["main_tokens"] and nt["main_tokens"] == rt["main_tokens"])
            title_j = token_jaccard(nt["main_tokens"], rt["main_tokens"])
            author_overlap = sorted(na & ra)
            if title_exact or title_j >= 0.75 or author_overlap:
                meta_hits.append({
                    "test_book": k, "test_title": tm["title"], "test_author": tm["author"],
                    "corpus_id": bid, "corpus_title": rb["title"], "corpus_author": rb["author"],
                    "in_corpus_v2_split": bool(bid in corpus_ids),
                    "title_exact_main": title_exact,
                    "title_jaccard": round(title_j, 3),
                    "author_surname_overlap": author_overlap,
                    "corpus_translator": rb["translator"],
                    "test_translator": tm["translator"],
                })
    # keep only same-work candidates (title match / sim) and author matches separately
    same_work = [h for h in meta_hits if h["title_exact_main"] or h["title_jaccard"] >= 0.75]
    same_author = [h for h in meta_hits if h["author_surname_overlap"] and not (h["title_exact_main"] or h["title_jaccard"] >= 0.75)]
    # exact 8-gram near-duplicate text check across all raw books and test books
    print("[leak] meta: tokenising raw books for near-duplicate text check ...", flush=True)
    test_keys = sorted(books)
    w2i = {}
    nxt = 0

    def ids_of(toks):
        nonlocal nxt
        a = np.empty(len(toks), dtype=np.uint32)
        get = w2i.get
        for j, w in enumerate(toks):
            v = get(w)
            if v is None:
                v = nxt; w2i[w] = v; nxt += 1
            a[j] = v
        return a

    test_tokens = {k: tokens_alnum(books[k]["clean"]) for k in test_keys}
    test_ids = {k: ids_of(test_tokens[k]) for k in test_keys}
    test_hash_raw = {k: rolling_hashes(test_ids[k], 8) for k in test_keys}
    test_h = {k: np.unique(test_hash_raw[k]) for k in test_keys}
    raw_tokens = {bid: tokens_alnum(strip_gutenberg_markers(rb["raw"])) for bid, rb in raw_books.items()}
    raw_ids = {bid: ids_of(raw_tokens[bid]) for bid in raw_books}
    raw_h = {bid: np.unique(rolling_hashes(raw_ids[bid], 8)) for bid in raw_books}
    print(f"[leak] meta: hashed {len(test_h)} test + {len(raw_h)} raw books ({time.time()-t0:.1f}s)", flush=True)
    near_dups = []
    containment_pairs = []
    best_per_test = {}
    for k in test_keys:
        qu = test_h[k]
        best = {"jaccard": 0.0, "id": None}
        for bid in raw_books:
            if bid == books[k]["bid"]:
                continue
            rh = raw_h[bid]
            if len(qu) == 0 or len(rh) == 0:
                continue
            # count intersection via searchsorted (no re-sorting of large arrays)
            if len(qu) <= len(rh):
                idx = np.searchsorted(rh, qu)
                ok = idx < len(rh)
                shared = int(np.count_nonzero(rh[idx[ok]] == qu[ok]))
            else:
                idx = np.searchsorted(qu, rh)
                ok = idx < len(qu)
                shared = int(np.count_nonzero(qu[idx[ok]] == rh[ok]))
            if shared == 0:
                continue
            jacc = shared / (len(qu) + len(rh) - shared)
            containment_test = shared / max(len(qu), 1)
            containment_corpus = shared / max(len(rh), 1)
            if jacc > best["jaccard"]:
                best = {"jaccard": jacc, "id": bid}
            flag_duplike = jacc >= 0.03 or (containment_test >= 0.02 and shared >= 100)
            if flag_duplike:
                # longest consecutive run of shared 8-grams in test book
                m = hash_member_count(test_hash_raw[k], rh)
                idx_true = np.flatnonzero(m)
                maxrun = 0
                if len(idx_true):
                    splits = np.where(np.diff(idx_true) != 1)[0] + 1
                    groups = np.split(idx_true, splits)
                    maxrun = max(len(g) for g in groups)
                rec = {
                    "test_book": k, "corpus_id": bid,
                    "corpus_title": raw_books[bid]["title"],
                    "shared_8grams": shared, "jaccard": round(jacc, 5),
                    "containment_test": round(containment_test, 5),
                    "containment_corpus": round(containment_corpus, 5),
                    "longest_shared_word_run": int(maxrun + 7) if maxrun else 0,
                }
                if jacc >= 0.03:
                    near_dups.append(rec)
                if containment_test >= 0.02 and shared >= 100:
                    containment_pairs.append(rec)
        best_per_test[k] = {"corpus_id": best["id"], "jaccard": round(best["jaccard"], 5)}
    near_dups.sort(key=lambda h: -h["jaccard"])
    containment_pairs.sort(key=lambda h: -h["containment_test"])
    # boilerplate / front matter checks
    boiler = {}
    corpus_header_lines = Counter()
    for bid, rb in raw_books.items():
        head, body, tail = front_and_back_matter(rb["raw"])
        for line in (head + "\n" + tail).splitlines():
            norm = " ".join(re.findall(r"[a-z0-9]+", line.casefold()))
            if len(norm.split()) >= 4:
                corpus_header_lines[norm] += 1
    for k in test_keys:
        head, body, tail = front_and_back_matter(books[k]["raw"])
        lines = [l.strip() for l in (head + "\n" + tail).splitlines() if l.strip()]
        shared = []
        for line in lines:
            norm = " ".join(re.findall(r"[a-z0-9]+", line.casefold()))
            if len(norm.split()) >= 4 and corpus_header_lines.get(norm, 0) >= 1:
                shared.append(line[:120])
        body_lines = [l.strip() for l in body.splitlines()]
        # first 80 non-empty body lines as front/epigraph zone
        front = body_lines[:80]
        quote_lines = [l for l in front if (('"' in l or "“" in l or l.startswith("'")) and 3 <= len(l.split()) <= 40)]
        # check quote lines' 8-word shingle overlap against raw corpus sets
        quote_matches = []
        for line in quote_lines[:20]:
            toks = tokens_alnum(line)
            if len(toks) < 8:
                continue
            q = np.unique(rolling_hashes(ids_of(toks), 8))
            hit = None
            for bid in raw_books:
                if bid == books[k]["bid"]:
                    continue
                rh = raw_h[bid]
                if len(rh) == 0:
                    continue
                idx = np.searchsorted(rh, q)
                ok = idx < len(rh)
                if np.count_nonzero(rh[idx[ok]] == q[ok]) > 0:
                    hit = bid; break
            if hit is not None:
                quote_matches.append({"line": line[:140], "corpus_id": hit})
        boiler[k] = {
            "header_footer_lines_total": len(lines),
            "shared_boilerplate_lines": len(shared),
            "shared_examples": shared[:5],
            "front_quote_like_lines": len(quote_lines),
            "front_quote_line_corpus_matches": quote_matches[:5],
            "front_quote_match_count": len(quote_matches),
        }
    out["metadata_and_near_duplicates"] = {
        "test_books": test_meta,
        "same_work_matches": same_work[:50],
        "same_work_match_count": len(same_work),
        "same_author_matches": same_author[:50],
        "same_author_match_count": len(same_author),
        "near_duplicate_pairs_jaccard_ge_0.03": near_dups[:40],
        "near_duplicate_pair_count": len(near_dups),
        "containment_same_work_pairs_ge_0.02": containment_pairs[:40],
        "containment_same_work_pair_count": len(containment_pairs),
        "containment_note": ("title/author metadata alone misses same works bundled under another Gutenberg id "
                            "(e.g. a play inside 'Complete Works' / multi-volume editions); high word-8gram "
                            "containment (>=2% of a test book's shingles and >=100 shared) flags same-work text "
                            "duplication even when normalised titles differ."),
        "best_match_per_test_book": best_per_test,
        "boilerplate_and_front_matter": boiler,
        "seconds": round(time.time() - t0, 1),
    }
    print(f"[leak] meta/near-dup done same_work={len(same_work)} same_author={len(same_author)} "
          f"near_dup_pairs={len(near_dups)} ({time.time()-t0:.1f}s)", flush=True)


def run_audit(skip_meta=False, log=print):
    t0 = time.time()
    shas_before = sha_check()
    if not all(v["ok"] for v in shas_before.values()):
        raise SystemExit(f"frozen sha mismatch before leakage audit: {shas_before}")
    tasks, meta = load_v1_tasks()
    books = book_texts()
    out = {
        "meta": {"suite": "general_semantics_v1+v2", "frozen_shas_before": shas_before,
                 "n_books": len(books), "v2_targets_read": False,
                 "note": "v2 task file is never opened by this script; leaked spans use book clean text only"},
    }
    shingle_overlap_word_audit(books, tasks, out)
    shingle_overlap_bpe_audit(books, tasks, out)
    if not skip_meta:
        meta_and_dup_audit(books, out)
    out["meta"]["frozen_shas_after"] = sha_check()
    out["meta"]["all_shas_unchanged"] = all(v["ok"] for v in out["meta"]["frozen_shas_after"].values())
    out["meta"]["seconds"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "leakage_audit_results.json"))
    ap.add_argument("--skip-meta", action="store_true")
    args = ap.parse_args()
    out = run_audit(skip_meta=args.skip_meta)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[leak] wrote {args.out} in {out['meta']['seconds']}s shas_ok={out['meta']['all_shas_unchanged']}")


if __name__ == "__main__":
    main()
