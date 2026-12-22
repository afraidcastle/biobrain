"""tasks_v1.py — verifiable thinking tasks generated from corpus_v2 + synthetic.

Task kinds
  cloze_mc     pick the missing content word from 4 options (from stream books;
               marked memory_book=True when from the 4 books in the SDR store)
  cloze_open   same prompt, generate the missing word (verifier: exact first word)
  order_perm   order 4 consecutive sentences; 24 candidate permutations scored
  sort_numbers sort 4 numbers ascending; 4 candidate answers
  arith_mcq    1-2 step word arithmetic; 4 numeric options
  arith_open   same word arithmetic; generate the number (verifier: numeric exact)

Output: think_tasks_v1.jsonl (deterministic seed 42).
"""
import argparse
import itertools
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
C2 = ROOT / "corpus_v2"
STREAM = C2 / "stream"
MEM_BOOKS = {"pg1023", "pg1257", "pg145", "pg16328"}   # first 4 stream books read by migration
STOP = set("the a an and or but if of to in on at for with from by as is are was were be been being "
           "this that these those it its he she they them his her their him her we you i not no "
           "had has have do does did will would could should can may might must than then so "
           "there here what when where who which how why all any both each few more most other "
           "some such only own same too very just now into over under again further once about "
           "after before between out up down off on".split())
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")


def load_books():
    meta = json.loads((C2 / "meta.json").read_text(encoding="utf-8"))
    titles = {str(b["id"]): b.get("title", "") for b in meta.get("books", [])}
    out = []
    for p in sorted(STREAM.glob("*.txt")):
        bid = p.stem.replace("pg", "")
        text = p.read_text(encoding="utf-8", errors="ignore")
        out.append({"file": p.stem, "id": bid, "title": titles.get(bid, p.stem),
                    "text": text[:30000], "memory_book": p.stem in MEM_BOOKS})
    return out


def sentences_of(text):
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    out = []
    for s in parts:
        s = re.sub(r"\s+", " ", s).strip()
        ws = WORD_RE.findall(s)
        if not (6 <= len(ws) <= 32) or len(s) > 260:
            continue
        low = s.lower()
        if any(bad in low for bad in ("contents", "project gutenberg", "chapter ")):
            continue
        if sum(1 for w in ws if len(w) >= 3 and w[0].islower()) < 4:
            continue
        out.append(s)
    return out


def content_words(sentence):
    out = []
    for m in WORD_RE.finditer(sentence):
        w = m.group(0)
        if len(w) >= 4 and w.lower() not in STOP and w.isascii():
            out.append((m.start(), m.end(), w))
    return out


def make_cloze_tasks(books, rng, n_mem=60, n_unseen=40):
    tasks, open_pool = [], []
    pool_words = []
    by_book = {}
    for b in books:
        sents = sentences_of(b["text"])
        by_book[b["file"]] = sents
        for s in sents:
            for _, _, w in content_words(s):
                pool_words.append(w.lower())
    pool_words = sorted(set(pool_words))
    n_mem_books = max(1, sum(1 for b in books if b["memory_book"]))
    n_unseen_books = max(1, sum(1 for b in books if not b["memory_book"]))
    for b in books:
        sents = list(by_book[b["file"]])
        rng.shuffle(sents)
        want = max(1, round((n_mem if b["memory_book"] else n_unseen) /
                            (n_mem_books if b["memory_book"] else n_unseen_books)))
        made = 0
        for si, s in enumerate(sents):
            if made >= want:
                break
            cands = content_words(s)
            if len(cands) < 2:
                continue
            start, end, target = rng.choice(cands)
            tl = target.lower()
            if tl in STOP or len(tl) < 4 or len(set(tl)) < 2:
                continue
            prefix = s[:start]
            # ensure enough left context; prepend the preceding sentence if needed
            if len(re.findall(r"[A-Za-z]+", prefix)) < 5:
                prev = sents[si - 1] if si > 0 else ""
                candidate_prefix = (prev + " " + prefix).strip()
                if len(candidate_prefix) <= 240:
                    prefix = candidate_prefix
            if len(re.findall(r"[A-Za-z]+", prefix)) < 5:
                continue
            distract = []
            tries = 0
            while len(distract) < 3 and tries < 120:
                tries += 1
                w = rng.choice(pool_words)
                if w == tl or w in distract or len(w) < 3:
                    continue
                if abs(len(w) - len(tl)) > 4:
                    continue
                distract.append(w)
            if len(distract) < 3:
                continue
            options = distract + [target]
            rng.shuffle(options)
            ans_idx = [o.lower() for o in options].index(tl)
            tid = f"cloze-{b['file']}-{len(tasks):03d}"
            tasks.append({
                "id": tid, "kind": "cloze_mc", "prompt": prefix,
                "candidates": options, "answer": ans_idx, "answer_text": target,
                "meta": {"book": b["file"], "title": b["title"],
                         "memory_book": b["memory_book"], "sentence": s},
            })
            if b["memory_book"]:
                open_pool.append({
                    "id": tid + "-open", "kind": "cloze_open", "prompt": prefix,
                    "answer_text": target,
                    "meta": {"book": b["file"], "title": b["title"],
                             "memory_book": True, "sentence": s},
                })
            made += 1
    rng.shuffle(open_pool)
    return tasks, open_pool[:30]


def make_order_tasks(books, rng, n=24):
    tasks = []
    unseen = [b for b in books if not b["memory_book"]]
    for b in unseen:
        if len(tasks) >= n:
            break
        sents = sentences_of(b["text"])
        made = 0
        for i in range(0, len(sents) - 4, 5):
            if len(tasks) >= n or made >= 2:
                break
            chunk = sents[i:i + 4]
            wc = sum(len(WORD_RE.findall(s)) for s in chunk)
            if not (24 <= wc <= 62) or len(set(chunk)) < 4:
                continue
            if sum(len(s) for s in chunk) > 420:
                continue
            perms = list(itertools.permutations(range(4)))
            rng.shuffle(perms)
            cands = [" ".join(chunk[j] for j in p) for p in perms]
            ans = [p for p in perms].index((0, 1, 2, 3))
            tasks.append({
                "id": f"order-{b['file']}-{len(tasks):02d}", "kind": "order_perm",
                "prompt": "\n", "candidates": cands, "answer": ans,
                "answer_text": cands[ans],
                "meta": {"book": b["file"], "title": b["title"], "sentences": chunk},
            })
            made += 1
    return tasks


def make_sort_tasks(rng, n=30):
    tasks = []
    for i in range(n):
        nums = rng.sample(range(1, 100), 4)
        correct = ", ".join(map(str, sorted(nums)))
        opts = {correct}
        tries = 0
        while len(opts) < 4 and tries < 40:
            tries += 1
            p = nums[:]
            rng.shuffle(p)
            opts.add(", ".join(map(str, p)))
        opts = sorted(opts)
        rng.shuffle(opts)
        ans = opts.index(correct)
        prompt = "Sort these numbers from smallest to largest: " + ", ".join(map(str, nums)) + " -> "
        tasks.append({
            "id": f"sort-{i:03d}", "kind": "sort_numbers", "prompt": prompt,
            "candidates": opts, "answer": ans, "answer_text": correct,
            "meta": {"numbers": nums},
        })
    return tasks


def _arith_items(rng, n):
    names = ["Tom", "Maya", "Sam", "Ali", "Nora", "Ben", "Ivy", "Leo"]
    items = []
    for i in range(n):
        kind = i % 4
        name = rng.choice(names)
        a = rng.randint(4, 19)
        if kind == 0:
            b = rng.randint(1, a - 1)
            c = a - b
            prompt = f"{name} has {a} apples. {name} eats {b} of them. How many apples are left? Answer: "
        elif kind == 1:
            b = rng.randint(1, 9)
            c = a + b
            prompt = f"{name} has {a} coins and finds {b} more. How many coins does {name} have now? Answer: "
        elif kind == 2:
            red, blue = rng.randint(1, 12), rng.randint(1, 12)
            c = red + blue
            prompt = f"A box has {red} red balls and {blue} blue balls. How many balls are in the box? Answer: "
        else:
            b = rng.randint(2, 8)
            c = a + b - 3
            prompt = f"{name} has {a} stickers, gets {b} more, then gives 3 away. How many stickers now? Answer: "
        items.append({"prompt": prompt, "answer": str(c), "i": i})
    return items


def make_arith_tasks(rng, n_mcq=30, n_open=30):
    items = _arith_items(rng, n_mcq + n_open)
    mcq, opent = [], []
    for it in items[:n_mcq]:
        gold = int(it["answer"])
        opts = {str(gold)}
        while len(opts) < 4:
            delta = rng.choice([-3, -2, -1, 1, 2, 3, 4])
            v = max(0, gold + delta)
            opts.add(str(v))
        opts = sorted(opts, key=lambda x: int(x))
        rng.shuffle(opts)
        mcq.append({
            "id": f"arith-{it['i']:03d}", "kind": "arith_mcq", "prompt": it["prompt"],
            "candidates": opts, "answer": opts.index(str(gold)), "answer_text": str(gold),
            "meta": {},
        })
    for it in items[n_mcq:n_mcq + n_open]:
        opent.append({
            "id": f"arith-{it['i']:03d}-open", "kind": "arith_open",
            "prompt": it["prompt"], "answer_text": str(int(it["answer"])), "meta": {},
        })
    return mcq, opent


def generate_all(seed=42, out_path=None):
    rng = random.Random(seed)
    books = load_books()
    cloze, open_cloze = make_cloze_tasks(books, rng)
    order = make_order_tasks(books, rng)
    sort_t = make_sort_tasks(rng)
    arith_mcq, arith_open = make_arith_tasks(rng)
    tasks = cloze + open_cloze + order + sort_t + arith_mcq + arith_open
    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for t in tasks:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
    counts = {}
    for t in tasks:
        counts[t["kind"]] = counts.get(t["kind"], 0) + 1
    print(f"[tasks_v1] {len(tasks)} tasks -> {out_path} | {counts} | "
          f"memory_book cloze {sum(1 for t in cloze if t['meta']['memory_book'])}/{len(cloze)}")
    return tasks


def load_tasks(path=None):
    path = Path(path or (ROOT / "think_tasks_v1.jsonl"))
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default=str(ROOT / "think_tasks_v1.jsonl"))
    args = ap.parse_args()
    generate_all(seed=args.seed, out_path=args.out)


if __name__ == "__main__":
    main()
