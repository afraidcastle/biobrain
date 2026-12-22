"""corpus_v2.py — clean, expanded, deduplicated Project Gutenberg corpus.

Steps
  1. copy cached raw books from the scratch cache (top_books/, books/) into
     data/gutenberg_raw/ (raw Gutenberg files with headers);
  2. fetch more English books from the Gutendex catalogue + gutenberg.org
     (polite UA, small thread pool, cached to data/gutenberg_raw/pg{id}.txt);
  3. clean every book: strip the Project Gutenberg license header/footer
     (*** START/END *** markers), normalise unicode/whitespace, filter short
     or likely non-English texts, dedupe by content hash;
  4. deterministic split: train 89% / val 5% / stream 6% (whole books only);
  5. write corpus_v2/ (train.txt, val.txt, stream/{id}.txt, books_meta.json,
     meta.json) and BPE-ready text.

Usage
    python3.13 corpus_v2.py --target 350          # fetch to 350 raw books + clean
    python3.13 corpus_v2.py --fetch 40            # only download up to 40 new
    python3.13 corpus_v2.py --clean-only          # clean whatever is cached
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import re
import shutil
import time
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRATCH = Path(r"C:\Users\User\AppData\Local\hermes\cache\scratch")
RAW = ROOT / "data" / "gutenberg_raw"
OUT = ROOT / "corpus_v2"
UA = "BioBrain-corpus-builder/1.0 (personal non-commercial research; polite rate)"

START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", re.I | re.S)
TITLE_RE = re.compile(r"The Project Gutenberg eBook of (.+)", re.I)
STOP = (" the ", " and ", " of ", " to ", " in ", " that ")


def http_get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def copy_cached():
    RAW.mkdir(parents=True, exist_ok=True)
    copied = 0
    for sub in ("top_books", "books"):
        d = SCRATCH / sub
        if not d.exists():
            continue
        for p in d.glob("pg*.txt"):
            m = re.match(r"pg(\d+)\.txt$", p.name)
            if not m or p.stat().st_size < 5000:
                continue
            dst = RAW / p.name
            if not dst.exists():
                shutil.copy2(p, dst)
                copied += 1
    return copied


def gutendex_ids(pages=25):
    ids = []
    for pg in range(1, pages + 1):
        data = None
        for attempt in range(4):
            try:
                data = json.loads(http_get(f"https://gutendex.com/books/?languages=en&page={pg}", timeout=45))
                break
            except Exception as e:
                print(f"[gutendex] page {pg} attempt {attempt+1} failed: {e}", flush=True)
                time.sleep(2 + 2 * attempt)
        if not data:
            print(f"[gutendex] page {pg} giving up; ids so far {len(ids)}")
            break
        res = data.get("results") or []
        if not res:
            break
        for b in res:
            fm = b.get("formats") or {}
            if any(k.startswith("text/plain") for k in fm):
                ids.append(int(b["id"]))
        if not data.get("next"):
            break
        print(f"[gutendex] page {pg}: {len(ids)} ids so far", flush=True)
    return ids


def _download(job):
    bid, dest = job
    if dest.exists() and dest.stat().st_size > 5000:
        return bid, "cached"
    for url in (f"https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt",
                f"https://www.gutenberg.org/ebooks/{bid}.txt.utf-8"):
        try:
            data = http_get(url, timeout=35)
            if len(data) > 5000:
                dest.write_bytes(data)
                return bid, "ok"
        except Exception:
            continue
    return bid, "fail"


def fetch_more(target=350, cap=450):
    RAW.mkdir(parents=True, exist_ok=True)
    have = {int(m.group(1)) for p in RAW.glob("pg*.txt")
            for m in [re.match(r"pg(\d+)\.txt$", p.name)] if m}
    need = max(0, int(target) - len(have))
    if need <= 0:
        print(f"[fetch] already have {len(have)} raw books (target {target})")
        return []
    print(f"[fetch] have {len(have)}, want {target} -> fetching up to {need} new")
    ids = [i for i in gutendex_ids(pages=max(25, need // 16 + 5)) if i not in have][:min(cap, need)]
    jobs = [(i, RAW / f"pg{i}.txt") for i in ids]
    ok = cached = fail = 0
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        for n, (bid, st) in enumerate(ex.map(_download, jobs), 1):
            if st == "ok":
                ok += 1
            elif st == "cached":
                cached += 1
            else:
                fail += 1
            if n % 25 == 0:
                print(f"[fetch] {n}/{len(jobs)} ok={ok} fail={fail} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[fetch] done: downloaded {ok}, cached {cached}, failed {fail}, total raw {len(list(RAW.glob('pg*.txt')))}")
    return ids


def clean_book(raw):
    t = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    title = ""
    m = TITLE_RE.search(t[:2000])
    if m:
        title = m.group(1).strip()
    marked = False
    ms = START_RE.search(t)
    if ms:
        t = t[ms.end():]
        marked = True
    me = END_RE.search(t)
    if me:
        t = t[:me.start()]
        marked = True
    # no markers: drop an obvious PG header block if present in the first 6k chars
    if not marked and "gutenberg" in t[:6000].lower():
        lines = t.split("\n")
        cut = 0
        for i, ln in enumerate(lines[:160]):
            if re.match(r"^(Title|Author|Release date|Language|Credits|Contents)\s*:", ln):
                cut = i + 1
            elif cut and ln.strip() == "" and i > cut + 1:
                cut = i + 1
                break
        t = "\n".join(lines[cut:])
    t = unicodedata.normalize("NFKC", t)
    t = t.replace("\u00ad", "")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t, title, marked


def clean_all():
    OUT.mkdir(parents=True, exist_ok=True)
    sdir = OUT / "stream"
    sdir.mkdir(exist_ok=True)
    for old in sdir.glob("*.txt"):
        old.unlink()
    files = sorted(RAW.glob("pg*.txt"), key=lambda p: int(re.search(r"(\d+)", p.name).group(1)))
    docs, seen, stats = [], {}, {"raw_files": len(files), "no_markers": 0, "short": 0,
                                 "non_english": 0, "dupes": 0, "kept": 0}
    for p in files:
        bid = int(re.search(r"(\d+)", p.name).group(1))
        try:
            raw = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        text, title, marked = clean_book(raw)
        if not marked:
            stats["no_markers"] += 1
        if len(text) < 15000:
            stats["short"] += 1
            continue
        low = text.lower()
        if sum(low.count(w) for w in STOP) / max(len(text), 1) < 0.012:
            stats["non_english"] += 1
            continue
        h = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if h in seen:
            stats["dupes"] += 1
            continue
        seen[h] = bid
        docs.append({"id": bid, "title": title or f"pg{bid}", "chars": len(text),
                     "sha1": h[:16], "text": text})
        stats["kept"] += 1
        if len(docs) % 50 == 0:
            print(f"[clean] processed {len(docs)} kept ...", flush=True)

    rng = random.Random(42)
    rng.shuffle(docs)
    n = len(docs)
    n_val = max(4, int(round(0.05 * n)))
    n_stream = max(4, int(round(0.06 * n)))
    val_docs = docs[:n_val]
    stream_docs = docs[n_val:n_val + n_stream]
    train_docs = docs[n_val + n_stream:]

    def joined(ds):
        return "\n\n".join(d["text"] for d in ds) + "\n"

    (OUT / "train.txt").write_text(joined(train_docs), encoding="utf-8")
    (OUT / "val.txt").write_text(joined(val_docs), encoding="utf-8")
    for d in stream_docs:
        (OUT / "stream" / f"pg{d['id']}.txt").write_text(d["text"], encoding="utf-8")

    meta = {
        "version": 2, "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cleaning": stats,
        "split": {"docs_total": n, "train": len(train_docs), "val": len(val_docs),
                  "stream": len(stream_docs)},
        "chars": {"train": sum(d["chars"] for d in train_docs),
                  "val": sum(d["chars"] for d in val_docs),
                  "stream": sum(d["chars"] for d in stream_docs)},
        "train_ids": [d["id"] for d in train_docs],
        "val_ids": [d["id"] for d in val_docs],
        "stream_ids": [d["id"] for d in stream_docs],
        "books": [{k: d[k] for k in ("id", "title", "chars", "sha1")} for d in docs],
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[clean] kept {n} books ({stats['raw_files']} raw): train {len(train_docs)} / "
          f"val {len(val_docs)} / stream {len(stream_docs)} | "
          f"chars train {meta['chars']['train']/1e6:.1f}M val {meta['chars']['val']/1e6:.1f}M "
          f"stream {meta['chars']['stream']/1e6:.1f}M | stats {stats}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=350, help="target total raw books")
    ap.add_argument("--fetch", type=int, default=None, help="stop after this many NEW downloads")
    ap.add_argument("--clean-only", action="store_true")
    ap.add_argument("--no-clean", action="store_true")
    args = ap.parse_args()
    copied = copy_cached()
    print(f"[copy] cached raw books copied: {copied} (raw dir has {len(list(RAW.glob('pg*.txt')))})")
    if not args.clean_only:
        if args.fetch is not None:
            fetch_more(target=len(list(RAW.glob("pg*.txt"))) + args.fetch, cap=args.fetch)
        else:
            fetch_more(target=args.target)
    if not args.no_clean:
        clean_all()


if __name__ == "__main__":
    main()
