"""build_eval_x10.py — corrected 10x held-out task builder (V3 BUILD3).

Fixes vs BUILD2:
  * reject answer words/substrings in prompt; one target per sentence (no
    sentence-cluster compounding);
  * exclude exact AND near-duplicate legacy think_tasks_v1 prompts (8-gram /
    normalized containment);
  * case-neutral options (all lowercase; no gold-uppercase cue);
  * token-length matched options (gold vs distractor token-length diff ~0);
  * token-exact in-prefix measured (text containment no longer overclaimed);
  * aligned control uses whole-word leading-space tokens, word-boundary
    prompts, round-trip token ids, and plausible whole-word distractors
    (never punctuation/subword golds or mid-word prompts);
  * per-book yield stays 280/180/48/40/60 (raises if a book is short).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))
from corpus_v2 import clean_book
from scale_memory_x10 import load_token_cache, TOKENS_PER_BOOK

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
SPACE_WORD_RE = re.compile(r" [A-Za-z]{4,}")
STOP = set("the a an and or but if of to in on at for with from by as is are was were be been being "
           "this that these those it its he she they them his her their him her we you i not no "
           "had has have do does did will would could should can may might must than then so "
           "there here what when where who which how why all any both each few more most other "
           "some such only own same too very just now into over under again further once about "
           "after before between out up down off on".split())


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def sentences_of(text):
    parts = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    out = []
    for s in parts:
        s = re.sub(r"\s+", " ", s).strip()
        ws = WORD_RE.findall(s)
        if not (6 <= len(ws) <= 32) or len(s) > 260:
            continue
        low = s.lower()
        if any(b in low for b in ("contents", "project gutenberg", "chapter ", "transcriber")):
            continue
        if sum(1 for w in ws if len(w) >= 3 and w[0].islower()) < 4:
            continue
        out.append(s)
    return out


def content_words(sentence):
    return [(m.start(), m.end(), m.group(0)) for m in WORD_RE.finditer(sentence)
            if len(m.group(0)) >= 4 and m.group(0).lower() not in STOP and m.group(0).isascii()]


def stored_tokens(bid, tok, vocab):
    p = ROOT / "corpus_v2/v2_16k/stream" / f"pg{bid}.bin"
    if p.exists():
        arr = np.memmap(p, dtype=np.uint16, mode="r")
        return [int(x) for x in np.array(arr[:min(TOKENS_PER_BOOK, len(arr))])]
    cache = ROOT / "corpus_v2/memory_x10_tokens" / f"pg{bid}.npy"
    arr = load_token_cache(cache, vocab_size=vocab, migrate=False)
    if arr is not None:
        return [int(x) for x in arr[:TOKENS_PER_BOOK]]
    raise FileNotFoundError(f"no stored token source for pg{bid}")


def stored_text(bid, tok, vocab):
    return tok.decode(stored_tokens(bid, tok, vocab))


def _tok_len(tok, s):
    return len(tok.encode(s).ids)


def _token_exact(prompt, stored, tok):
    """True when prompt encodes back to a contiguous token subsequence of stored."""
    pid = tok.encode(prompt).ids
    if not pid or len(pid) > len(stored):
        return False, None
    n = len(pid)
    first = pid[0]
    for i in range(0, len(stored) - n + 1):
        if stored[i] != first:
            continue
        if stored[i:i + n] == pid:
            nxt = stored[i + n] if i + n < len(stored) else None
            return True, nxt
    return False, None


def _near_legacy(prompt, legacy_shingles, legacy_norm):
    p = norm(prompt)
    if p in legacy_norm:
        return True
    if len(p) >= 40:
        for lp in legacy_norm:
            if len(lp) >= 40 and (p in lp or lp in p):
                return True
    words = re.findall(r"[a-z0-9']+", p)
    if len(words) >= 8:
        for i in range(len(words) - 7):
            if tuple(words[i:i + 8]) in legacy_shingles:
                return True
    return False


def make_natural_cloze(prefix_text, bid, title, group, want, rng, tok, legacy_shingles,
                       legacy_norm, pool_words, stored=None):
    sents = sentences_of(prefix_text)
    rng.shuffle(sents)
    out, seen = [], set()
    tok_cache = {}

    def tlen(w):
        if w not in tok_cache:
            tok_cache[w] = _tok_len(tok, w)
        return tok_cache[w]

    for s in sents:
        if len(out) >= want:
            break
        sid = hashlib.sha256(norm(s).encode()).hexdigest()[:16]
        cands = content_words(s)
        rng.shuffle(cands)
        chosen = None
        for start, end, target in cands:
            tl = target.lower()
            if len(tl) < 4 or len(set(tl)) < 2:
                continue
            prefix = s[:start].strip()
            if len(WORD_RE.findall(prefix)) < 5:
                continue
            np_ = norm(prefix)
            np_words = set(re.findall(r"[a-z0-9']+", np_))
            if tl in np_words or np_ in seen:
                continue
            if _near_legacy(prefix, legacy_shingles, legacy_norm):
                continue
            tlen_gold = tlen(tl)
            distract, tries = [], 0
            while len(distract) < 3 and tries < 600:
                tries += 1
                w = rng.choice(pool_words)
                if w == tl or w in distract or len(w) < 3:
                    continue
                if abs(len(w) - len(tl)) > 4:
                    continue
                if w in np_words:
                    continue
                if tlen(w) != tlen_gold:
                    continue
                distract.append(w)
            if len(distract) < 3:
                continue
            opts = distract + [tl]
            rng.shuffle(opts)
            ans = opts.index(tl)
            # one target per source sentence; no nested-prefix clustering
            chosen = (start, end, target, prefix, opts, ans, sid)
            break
        if chosen is None:
            continue
        start, end, target, prefix, opts, ans, sid = chosen
        seen.add(norm(prefix))
        pid = tok.encode(prefix).ids
        tid = tok.encode(target.lower()).ids
        meta = {"book": f"pg{bid}", "id": str(bid), "title": title,
                "group": group, "memory_book": group in ("stream_clean", "aligned"),
                "sentence_id": sid, "prompt_token_len": len(pid),
                "target_id": int(tid[0]) if tid else None,
                "prompt_in_prefix": norm(prefix) in norm(prefix_text),
                "option_token_lens": [tlen(o) for o in opts],
                "target_token_len": tlen(target.lower()),
                "gold_len_minus_distractor_mean": round(tlen(target.lower()) - sum(tlen(o) for o in opts if o != target.lower()) / 3.0, 4),
                "answer_in_prompt": False, "case_neutral": True}
        if stored is not None:
            exact, nxt = _token_exact(prefix, stored, tok)
            meta["prompt_token_exact"] = bool(exact)
            meta["target_token_follows"] = bool(
                exact and nxt is not None and tok.decode([int(nxt)]).strip().lower() == target.lower())
        else:
            meta["prompt_token_exact"] = None
            meta["target_token_follows"] = None
        out.append({
            "id": f"{group}-{bid}-{len(out):03d}", "kind": "cloze_mc",
            "prompt": prefix, "candidates": opts, "answer": ans,
            "answer_text": target.lower(), "group": group, "split": group, "meta": meta,
        })
    if len(out) < want:
        raise RuntimeError(f"{group} pg{bid}: only {len(out)}/{want} tasks generated")
    return out[:want]


def balance_answers(tasks):
    correct = [t["candidates"][int(t["answer"])] for t in tasks]
    for i, t in enumerate(tasks):
        opts = list(t["candidates"])
        gold = correct[i]
        opts.remove(gold)
        rng = random.Random(20261223 + i)
        rng.shuffle(opts)
        pos = i % 4
        opts.insert(pos, gold)
        t["candidates"] = opts
        t["answer"] = pos
    return tasks


def make_aligned(tokens, tok, bid, title, n_per_book, rng, legacy_shingles=None,
                 legacy_norm=None):
    """Valid positive control: whole-word leading-space golds, word-boundary prompts.

    Prompts are block-aligned token prefixes that round-trip exactly; gold is
    the actual next token and must be a whole alphabetic word with leading
    space; distractors are other whole-word tokens from the same book.
    """
    word_pool = []
    seen_w = set()
    for tid in tokens[:min(len(tokens), 7968)]:
        s = tok.decode([int(tid)])
        if s in seen_w or not SPACE_WORD_RE.fullmatch(s):
            continue
        if s.strip().lower() in STOP or len(s.strip()) < 4:
            continue
        if tok.encode(s).ids != [int(tid)]:
            continue
        seen_w.add(s); word_pool.append((int(tid), s))
    combos = []
    for st in range(0, max(1, len(tokens) - 2), 256):
        for L in list(range(16, 256, 8)) + [248, 255]:
            if st + L >= len(tokens):
                continue
            prompt_ids = tokens[st:st + L]
            p_dec = tok.decode(prompt_ids)
            if not p_dec or p_dec[-1] not in " \n\t.,;:!?'\"":
                continue
            if tok.encode(p_dec).ids != prompt_ids:
                continue
            gold = tok.decode([int(tokens[st + L])])
            if not SPACE_WORD_RE.fullmatch(gold):
                continue
            if tok.encode(gold).ids != [tokens[st + L]]:
                continue
            combos.append((st, L, p_dec, gold))
    rng.shuffle(combos)
    out, seen = [], set()
    for st, L, prompt, gold in combos:
        if len(out) >= n_per_book:
            break
        if norm(prompt) in seen:
            continue
        if _near_legacy(prompt, legacy_shingles or set(), legacy_norm or set()):
            continue
        gold_tid = int(tokens[st + L])
        distract = []
        gold_upper = bool(gold[1:2].isupper())
        # choose same-band whole words (similar char length and same case style)
        cands = [(tid, s) for tid, s in word_pool
                 if tid != gold_tid and s != gold and abs(len(s.strip()) - len(gold.strip())) <= 3
                 and bool(s[1:2].isupper()) == gold_upper]
        rng.shuffle(cands)
        for tid, s in cands:
            if s in distract:
                continue
            distract.append(s)
            if len(distract) == 3:
                break
        if len(distract) < 3:
            continue
        opts = distract + [gold]
        rng.shuffle(opts)
        seen.add(norm(prompt))
        out.append({
            "id": f"aligned-{bid}-{len(out):03d}", "kind": "cloze_mc",
            "prompt": prompt, "candidates": opts,
            "answer": opts.index(gold), "answer_text": gold,
            "group": "aligned", "split": "aligned",
            "meta": {"book": f"pg{bid}", "id": str(bid), "title": title,
                     "group": "aligned", "aligned": True, "memory_book": True,
                     "start_tok": int(st), "target_tok": int(st + L),
                     "L": int(L), "prompt_token_len": int(L),
                     "gold_token_id": gold_tid,
                     "prompt_token_exact": True, "target_token_follows": True,
                     "answer_in_prompt": False, "case_neutral": True,
                     "whole_word_gold": True, "option_token_lens": [1, 1, 1, 1]},
        })
    if len(out) < n_per_book:
        raise RuntimeError(f"aligned pg{bid}: only {len(out)}/{n_per_book}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(ROOT / "configs/x10_eval_splits.json"))
    ap.add_argument("--out", default=str(ROOT / "eval_x10_tasks.jsonl"))
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "corpus_v2/bpe_16k.json"))
    V = int(tok.get_vocab_size())
    meta = json.loads((ROOT / "corpus_v2/meta.json").read_text(encoding="utf-8"))
    titles = {str(b["id"]): b.get("title", "") for b in meta.get("books", [])}
    legacy_shingles, legacy_norm = set(), set()
    lf = ROOT / "think_tasks_v1.jsonl"
    if lf.exists():
        for line in lf.read_text(encoding="utf-8").splitlines():
            try:
                t = json.loads(line)
                if not t.get("prompt"):
                    continue
                p = norm(t["prompt"])
                legacy_norm.add(p)
                ws = re.findall(r"[a-z0-9']+", p)
                for i in range(max(0, len(ws) - 7)):
                    legacy_shingles.add(tuple(ws[i:i + 8]))
            except Exception:
                pass

    text_cache, tok_cache = {}, {}

    def prefix_tokens(bid):
        if bid not in tok_cache:
            tok_cache[bid] = stored_tokens(bid, tok, V)
        return tok_cache[bid]

    def prefix_text(bid):
        if bid not in text_cache:
            text_cache[bid] = stored_text(bid, tok, V)
        return text_cache[bid]

    pool_words = []
    for bid in splits["store_groups"]["stream_clean"]:
        for s in sentences_of(prefix_text(bid)[:30000]):
            pool_words.extend(w.lower() for _, _, w in content_words(s))
    pool_words = sorted(set(pool_words))

    tasks = []
    by_book_counts = {}
    for bid in splits["store_groups"]["stream_clean"]:
        ts = make_natural_cloze(prefix_text(bid), bid, titles.get(bid, f"pg{bid}"),
                                "stream_clean", 20, random.Random(args.seed + int(bid)), tok,
                                legacy_shingles, legacy_norm, pool_words, stored=prefix_tokens(bid))
        tasks.extend(ts); by_book_counts[f"stream_clean:pg{bid}"] = len(ts)
    for bid in splits["store_groups"]["lora_trained"]:
        ts = make_natural_cloze(prefix_text(bid), bid, titles.get(bid, f"pg{bid}"),
                                "lora_trained", 20, random.Random(args.seed + 1000 + int(bid)), tok,
                                legacy_shingles, legacy_norm, pool_words, stored=prefix_tokens(bid))
        tasks.extend(ts); by_book_counts[f"lora_trained:pg{bid}"] = len(ts)
    for bid in splits["store_groups"]["train_flag"]:
        ts = make_natural_cloze(prefix_text(bid), bid, titles.get(bid, f"pg{bid}"),
                                "train_flag", 10, random.Random(args.seed + 2000 + int(bid)), tok,
                                legacy_shingles, legacy_norm, pool_words, stored=prefix_tokens(bid))
        tasks.extend(ts); by_book_counts[f"train_flag:pg{bid}"] = len(ts)
    for bid in splits["store_groups"]["stream_clean"][:6]:
        toks = prefix_tokens(bid)
        ts = make_aligned(toks, tok, bid, titles.get(bid, f"pg{bid}"), 8,
                          random.Random(args.seed + 3000 + int(bid)),
                          legacy_shingles=legacy_shingles, legacy_norm=legacy_norm)
        tasks.extend(ts); by_book_counts[f"aligned:pg{bid}"] = len(ts)
    for bid in splits["unseen_eval_books"]:
        raw = ROOT / "data/gutenberg_raw" / f"pg{bid}.txt"
        text, _ti, _ma = clean_book(raw.read_text(encoding="utf-8", errors="ignore"))
        pool_u = sorted(set(w.lower() for s in sentences_of(text[:30000]) for _, _, w in content_words(s)))
        ts = make_natural_cloze(text[:30000], bid, titles.get(bid, f"pg{bid}"),
                                "unseen", 20, random.Random(args.seed + 4000 + int(bid)), tok,
                                legacy_shingles, legacy_norm, pool_u or pool_words, stored=None)
        for t in ts:
            t["meta"]["memory_book"] = False
        tasks.extend(ts); by_book_counts[f"unseen:pg{bid}"] = len(ts)

    for grp in ("stream_clean", "unseen", "aligned", "lora_trained", "train_flag"):
        balance_answers([t for t in tasks if t["group"] == grp])

    counts = {g: sum(1 for t in tasks if t["group"] == g)
              for g in ("stream_clean", "unseen", "aligned", "lora_trained", "train_flag")}
    assert counts == {"stream_clean": 280, "unseen": 180, "aligned": 48,
                      "lora_trained": 40, "train_flag": 60}, counts
    nat_mem = [t for t in tasks if t["group"] == "stream_clean"]
    in_prefix = sum(1 for t in nat_mem if t["meta"].get("prompt_in_prefix"))
    tok_exact = sum(1 for t in nat_mem if t["meta"].get("prompt_token_exact"))
    target_follow = sum(1 for t in nat_mem if t["meta"].get("target_token_follows"))
    answer_in_prompt = sum(1 for t in tasks if t["meta"].get("answer_in_prompt"))
    near_overlap = sum(1 for t in tasks if _near_legacy(t["prompt"], legacy_shingles, legacy_norm))
    exact_overlap = sum(1 for t in tasks if norm(t["prompt"]) in legacy_norm)
    case_cue = 0
    for t in tasks:
        gold = t["answer_text"].strip()
        others = [c.strip() for i, c in enumerate(t["candidates"]) if i != int(t["answer"])]
        if gold[:1].isupper() and others and all(not c[:1].isupper() for c in others):
            case_cue += 1
    gold_diffs = [t["meta"].get("gold_len_minus_distractor_mean", 0.0) for t in nat_mem]
    clusters = len({t["meta"].get("sentence_id") for t in tasks if t["meta"].get("sentence_id")})
    lens_mem = sorted(t["meta"]["prompt_token_len"] for t in tasks if t["group"] == "stream_clean")
    lens_unseen = sorted(t["meta"]["prompt_token_len"] for t in tasks if t["group"] == "unseen")

    def q(a, p):
        return a[min(len(a) - 1, int(round(p * (len(a) - 1))))] if a else None

    out = Path(args.out)
    out.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\n", encoding="utf-8")
    task_sha = hashlib.sha256(out.read_bytes()).hexdigest()
    meta_out = {
        "name": "x10_eval_tasks_v3",
        "split_file": str(Path(args.splits).relative_to(ROOT)),
        "split_sha256": hashlib.sha256(Path(args.splits).read_bytes()).hexdigest(),
        "task_file": out.name, "task_sha256": task_sha,
        "counts": counts, "per_book": by_book_counts,
        "in_prefix": f"{in_prefix}/280 (text containment)",
        "prompt_token_exact": f"{tok_exact}/280",
        "target_token_follows": f"{target_follow}/280",
        "legacy_overlap": exact_overlap,
        "legacy_near_overlap": near_overlap,
        "answer_in_prompt": answer_in_prompt,
        "case_cue_tasks": case_cue,
        "sentence_clusters": clusters,
        "gold_len_minus_distractor_mean": round(float(np.mean(gold_diffs)), 4) if gold_diffs else None,
        "aligned_whole_word_gold": sum(1 for t in tasks if t["group"] == "aligned" and t["meta"].get("whole_word_gold")),
        "seeds": {"tasks": args.seed},
        "prompt_len": {"stream_clean": {"min": q(lens_mem, 0), "median": q(lens_mem, .5), "max": q(lens_mem, 1)},
                       "unseen": {"min": q(lens_unseen, 0), "median": q(lens_unseen, .5), "max": q(lens_unseen, 1)}},
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta_out, indent=1), encoding="utf-8")
    print(json.dumps(meta_out, indent=1))


if __name__ == "__main__":
    main()
