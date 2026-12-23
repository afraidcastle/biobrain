"""build_general_semantics_v2.py — build/freeze the general-semantics suite v2 (blind pre-registered).

Builds `general_semantics_v2_tasks.jsonl` (+ `general_semantics_v2_tasks.meta.json`,
`configs/general_semantics_suite_v2.json`) from twelve frozen unseen multi-genre Gutenberg
books in `data/general_semantics_books_v2/`. Suite v1 is never modified.

Families (see general_semantics_protocol_v2.md):
  cloze_open   open-vocabulary next-word continuation; 432 items (36/book), unique gold word
               per item/suite, arbitrary 1-3 BPE token spans with >= 60 multi-token spans
  cloze_mc     same 432 items as 4-way choice; distractors balanced one each from
               same_left_word_frame / frequency_matched / entity_name_swap (same unseen book,
               same continuation token length, none in prompt, boundary-exact)
  paraphrase   144 cloze items x 2 templates from 6 pre-registered templates (T1..T6) -> 288
  lm_block     24 contiguous 1024-token mid-book held-out blocks (12 books x 2)

Usage:
  python3.13 build_general_semantics_v2.py            # build; refuses silent drift
  python3.13 build_general_semantics_v2.py --check    # recompute & compare to frozen file
  python3.13 build_general_semantics_v2.py --force    # overwrite frozen artifacts
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs
import general_semantics_v2 as gsv2

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) BioBrainResearch/1.0"


# ------------------------------------------------------------------ books

def _download_book(bid: int, dst: Path) -> str:
    """Download one raw Gutenberg book. curl with UA first (python fetch timed out before), urllib fallback."""
    url = gsv2.BOOK_URL.format(bid=bid)
    try:
        r = subprocess.run(["curl", "-sL", "-A", UA, "--max-time", "60", "-o", str(dst), url],
                           capture_output=True, timeout=90)
        if dst.exists() and dst.stat().st_size >= 5000 and r.returncode == 0:
            return "curl"
    except Exception:
        pass
    from urllib.request import Request, urlopen
    data = urlopen(Request(url, headers={"User-Agent": UA}), timeout=45).read()
    if len(data) < 5000:
        raise RuntimeError(f"download too small for pg{bid}")
    dst.write_bytes(data)
    return "urllib"


def ensure_books():
    """Ensure the twelve frozen v2 raw books exist; return manifest of raw paths + download methods."""
    gsv2.BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    info = {}
    for bid in gsv2.BOOK_IDS:
        p = gsv2.book_paths(bid)["raw"]
        if not p.exists() or p.stat().st_size < 5000:
            info[bid] = _download_book(bid, p)
        else:
            info[bid] = "cached"
    return info


def assert_unseen_split():
    """Assert none of the v2 book ids appear in corpus_v2 splits, raw cache, v1 books, or memory stores."""
    cm = json.loads((ROOT / "corpus_v2" / "meta.json").read_text(encoding="utf-8"))
    corpus_ids = set()
    for k in ("train_ids", "val_ids", "stream_ids"):
        corpus_ids |= {int(x) for x in cm.get(k, [])}
    rawdir = ROOT / "data" / "gutenberg_raw"
    raw_ids = ({int(p.name[2:-4]) for p in rawdir.iterdir()
                if p.name.startswith("pg") and p.name.endswith(".txt")}
               if rawdir.exists() else set())
    mem_path = ROOT / "configs" / "memory_x10_books.json"
    mem_ids = set()
    if mem_path.exists():
        mx = json.loads(mem_path.read_text(encoding="utf-8"))
        mem_ids = {int(b["id"]) for b in mx.get("books", [])}
    # x10 episodic/retrieval store docs + unseen eval books, if present
    x10_path = ROOT / "configs" / "x10_eval_splits.json"
    x10_ids = set()
    if x10_path.exists():
        x10 = json.loads(x10_path.read_text(encoding="utf-8"))
        for k in ("stream_clean", "lora_trained", "train_flag", "train_books"):
            x10_ids |= {int(x) for x in x10.get("store_groups", {}).get(k, [])}
        x10_ids |= {int(x) for x in x10.get("unseen_eval_books", [])}
        x10_ids |= {int(x) for x in x10.get("gate_cal_neg_books", [])}
    v1_ids = set(gs.BOOK_IDS)
    overlap = sorted(set(gsv2.BOOK_IDS) & (corpus_ids | raw_ids | mem_ids | x10_ids | v1_ids))
    if overlap:
        raise RuntimeError(f"v2 book ids overlap excluded sets: {overlap}")
    return {
        "v2_book_ids": list(gsv2.BOOK_IDS),
        "corpus_v2_ids": len(corpus_ids),
        "gutenberg_raw_ids": len(raw_ids),
        "memory_x10_books_ids": len(mem_ids),
        "x10_store_and_eval_ids": len(x10_ids),
        "v1_book_ids": sorted(v1_ids),
        "overlap": overlap,
    }


# ----------------------------------------------------------- token helpers

def _token_stream(text: str, tok):
    norm = re.sub(r"\s+", " ", text)
    enc = tok.encode(norm, add_special_tokens=False)
    nids = np.asarray(enc.ids, dtype=np.uint16)
    starts = np.asarray([o[0] for o in enc.offsets], dtype=np.int64)
    ends = np.asarray([o[1] for o in enc.offsets], dtype=np.int64)
    return norm, nids, starts, ends


def _tok_covering(starts: np.ndarray, pos: int) -> int:
    i = int(np.searchsorted(starts, pos, side="right")) - 1
    return max(i, 0)


def _sentence_spans(norm_text: str):
    seps = [m.end() for m in re.finditer(r"(?<=[.!?])\s+", norm_text)]
    starts = [0] + seps
    ends = seps + [len(norm_text)]
    out = []
    for a, b in zip(starts, ends):
        seg = norm_text[a:b]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg.rstrip())
        if trail <= lead:
            continue
        sa, sb = a + lead, a + trail
        s = norm_text[sa:sb]
        ws = gs.WORD_RE.findall(s)
        if not (6 <= len(ws) <= 32) or len(s) > 260:
            continue
        low = s.lower()
        if any(j in low for j in gs.JUNK):
            continue
        if sum(1 for w in ws if len(w) >= 3 and w[0].islower()) < 4:
            continue
        out.append((sa, sb, s))
    return out


# ---------------------------------------------------------- corpus counts

def train_token_counts() -> np.ndarray:
    """Token frequency counts over the frozen 16k train split (all tokens, chunked)."""
    train = np.memmap(gsv2.TRAIN_BIN, dtype=np.uint16, mode="r")
    counts = np.zeros(gs.VOCAB_SIZE, dtype=np.int64)
    step = 4_000_000
    for i in range(0, len(train), step):
        counts += np.bincount(np.asarray(train[i:i + step]), minlength=gs.VOCAB_SIZE)
    return counts


# ------------------------------------------------------------- vocab cache

def _vocab_ctx(text: str, bid: int, tok, token_counts: np.ndarray):
    """Lowercase content vocab grouped by continuation token length, with token ids + train freq."""
    cache = gsv2.book_paths(bid)["vocab"]
    sha = gs.sha256_text(text)
    if cache.exists():
        try:
            d = json.loads(cache.read_text(encoding="utf-8"))
            if d.get("text_sha256") == sha and "freq1" in d and "ids" in d:
                return ({int(k): v for k, v in d["by_len"].items()},
                        d["freq1"], {k: tuple(v) for k, v in d["ids"].items()},
                        {k: int(v) for k, v in d["tlen"].items()})
        except Exception:
            pass
    ws = [w for w in sorted(set(gs.words_lower(text)))
          if w.isascii() and w.isalpha() and len(w) >= gs.MIN_WORD_LEN and w not in gs.STOP]
    encs = tok.encode_batch([" " + w for w in ws], add_special_tokens=False)
    by_len, freq1, ids_map, tlen = {}, {}, {}, {}
    for w, e in zip(ws, encs):
        tl = len(e.ids)
        tlen[w] = tl
        ids_map[w] = tuple(int(x) for x in e.ids)
        freq1[w] = int(token_counts[e.ids[0]]) if e.ids else 0
        if 1 <= tl <= gs.MAX_ANSWER_TOKENS:
            by_len.setdefault(tl, []).append(w)
    cache.write_text(json.dumps({"text_sha256": sha,
                                 "by_len": {str(k): v for k, v in by_len.items()},
                                 "freq1": freq1,
                                 "ids": {k: list(v) for k, v in ids_map.items()},
                                 "tlen": tlen}), encoding="utf-8")
    return by_len, freq1, ids_map, tlen


def _book_context(bid: int, tok, token_counts: np.ndarray):
    text, raw_ids = gsv2.load_book(bid)
    norm, nids, starts, ends = _token_stream(text, tok)
    spans = _sentence_spans(norm)
    by_len, freq1, ids_map, tlen = _vocab_ctx(text, bid, tok, token_counts)
    wseq = gs.words_lower(text)
    follow = {}
    for a, b in zip(wseq, wseq[1:]):
        follow.setdefault(a, set()).add(b)
    lowset = set(wseq)
    caps = sorted({w for w in re.findall(r"\b[A-Z][a-z]{2,}\b", text)
                   if w.lower() not in lowset and w.lower() not in gs.STOP})
    cap_encs = tok.encode_batch([" " + n for n in caps], add_special_tokens=False)
    names_by_len = {}
    for nm, e in zip(caps, cap_encs):
        tl = len(e.ids)
        if 1 <= tl <= gs.MAX_ANSWER_TOKENS:
            names_by_len.setdefault(tl, []).append((nm, tuple(int(x) for x in e.ids)))
    # frequency-sorted vocab per token length (built lazily)
    return {"bid": bid, "text": text, "raw_ids": raw_ids, "norm": norm, "nids": nids,
            "starts": starts, "ends": ends, "spans": spans, "by_len": by_len, "freq1": freq1,
            "ids": ids_map, "tlen": tlen, "follow": follow, "names_by_len": names_by_len,
            "freq_sorted": {}}


def _freq_sorted_for(ctx, tl: int):
    fs = ctx["freq_sorted"].get(tl)
    if fs is None:
        freqs = ctx["freq1"]
        items = sorted((freqs[w], w) for w in ctx["by_len"].get(tl, []))
        fs = ([f for f, _ in items], [w for _, w in items])
        ctx["freq_sorted"][tl] = fs
    return fs


def _cond_word(w: str, gold: str, prompt_words: set, tl: int, ctx) -> bool:
    return (w != gold and w.isascii() and w.isalpha() and w.islower()
            and len(w) >= gs.MIN_WORD_LEN and w not in gs.STOP and w not in prompt_words
            and ctx["tlen"].get(w) == tl)


def _fast_boundary(pid: list[int], prompt: str, word_ids: tuple[int, ...], name: str, tok) -> bool:
    return gs.encode(prompt + " " + name) == pid + list(word_ids)


def _frame_pool(ctx, prompt_words: list[str], gold: str, tl: int):
    left = prompt_words[-1] if prompt_words else ""
    pw = set(prompt_words)
    return sorted(w for w in ctx["follow"].get(left, ())
                  if _cond_word(w, gold, pw, tl, ctx))


def _freq_pool(ctx, prompt_words: list[str], gold: str, tl: int):
    pw = set(prompt_words)
    g = ctx["freq1"].get(gold, 0)
    lo_c = (g + 1) / 2.0 - 1.0
    hi_c = 2.0 * (g + 1) - 1.0
    freqs, words = _freq_sorted_for(ctx, tl)
    i0 = bisect.bisect_left(freqs, lo_c - 1e-9)
    i1 = bisect.bisect_right(freqs, hi_c + 1e-9)
    out = []
    for w in words[i0:i1]:
        if _cond_word(w, gold, pw, tl, ctx):
            out.append(w)
    return out


def _entity_pool(ctx, pid: list[int], prompt: str, prompt_words: list[str], gold: str, tl: int, tok):
    pw = set(prompt_words)
    out = []
    for nm, ids in ctx["names_by_len"].get(tl, []):
        if nm.lower() == gold or nm.lower() in pw:
            continue
        if _fast_boundary(pid, prompt, ids, nm, tok):
            out.append(nm)
    return out


def _has_all_pools(ctx, c, tok) -> bool:
    prompt_words = gs.words_lower(c["prompt"])
    tl = c["tl"]
    if not _frame_pool(ctx, prompt_words, c["gold"], tl):
        return False
    if not _freq_pool(ctx, prompt_words, c["gold"], tl):
        return False
    return bool(_entity_pool(ctx, c["pid"], c["prompt"], prompt_words, c["gold"], tl, tok))


# ------------------------------------------------------- candidate building

def _candidate_list(ctx, tok, used_golds: set, forbidden_words: set):
    norm, nids, starts, ends = ctx["norm"], ctx["nids"], ctx["starts"], ctx["ends"]
    spans = ctx["spans"]
    cands = []
    for si, (sa, sb, s) in enumerate(spans):
        for m in gs.WORD_RE.finditer(s):
            w = m.group(0)
            if not (w.isascii() and w.isalpha()) or not w.islower():
                continue
            gold = w.lower()
            if not gs.content_target_ok(gold) or gold in used_golds or gold in forbidden_words:
                continue
            ws, we = sa + m.start(), sa + m.end()
            t_a = _tok_covering(starts, ws)
            if norm[starts[t_a]:ws].strip() != "":
                continue
            t_hi = t_a
            while t_hi < len(nids) - 1 and ends[t_hi] < we:
                t_hi += 1
            if ends[t_hi] != we:
                continue
            if t_hi - t_a + 1 > gs.MAX_ANSWER_TOKENS:
                continue
            sent_before = len(gs.WORD_RE.findall(s[:m.start()]))
            p_start = sa
            if sent_before < 6:
                if si == 0:
                    continue
                pa, pb, ps = spans[si - 1]
                if len(gs.WORD_RE.findall(ps)) < 6:
                    continue
                p_start = pa
            p_lo = _tok_covering(starts, p_start)
            pid = [int(x) for x in nids[p_lo:t_a]]
            aid = [int(x) for x in nids[t_a:t_hi + 1]]
            answer = gs.decode(aid)
            prompt = gs.decode(pid)
            if answer.strip().lower() != gold:
                continue
            if answer != " " + gold:
                continue                     # v2: gold must be whitespace-separated (so MC options tokenize identically)
            if gs.encode(prompt) != pid or gs.encode(answer) != aid:
                continue
            if re.search(rf"\b{re.escape(gold)}\b", prompt.lower()):
                continue
            if not (gs.MIN_PROMPT_TOKENS <= len(pid) <= gs.PROMPT_MAX_TOKENS):
                continue
            if len(pid) + len(aid) > gs.LM_CTX - 4:
                continue
            if not gs.contiguous_in_book(nids, pid + aid):
                continue
            cands.append({"sentence_idx": si, "sentence": s, "prompt": prompt, "answer": answer,
                          "gold": gold, "prev_used": p_start != sa, "pid": pid, "aid": aid,
                          "tl": len(aid)})
    return cands


def select_book_items(bid: int, tok, token_counts, used_golds: set):
    """Deterministically select 36 items for one book (up to 8 multi-token first, unique golds, all pools)."""
    ctx = _book_context(bid, tok, token_counts)
    forbidden = gsv2.template_words_lower()
    cands = _candidate_list(ctx, tok, used_golds, forbidden)
    rng = random.Random(f"{gsv2.SEED}:select:{bid}")
    rng.shuffle(cands)
    chosen = []
    chosen_idx = set()
    n_multi = 0
    # pass 1: multi-token quota
    for idx, c in enumerate(cands):
        if n_multi >= gsv2.MULTI_TOKEN_QUOTA_PER_BOOK:
            break
        if c["tl"] < 2 or c["gold"] in used_golds:
            continue
        if not _has_all_pools(ctx, c, tok):
            continue
        used_golds.add(c["gold"])
        chosen.append(c)
        chosen_idx.add(idx)
        n_multi += 1
    # pass 2: fill to ITEMS_PER_BOOK
    for idx, c in enumerate(cands):
        if len(chosen) >= gsv2.ITEMS_PER_BOOK:
            break
        if idx in chosen_idx or c["gold"] in used_golds:
            continue
        if not _has_all_pools(ctx, c, tok):
            continue
        used_golds.add(c["gold"])
        chosen.append(c)
        chosen_idx.add(idx)
    if len(chosen) < gsv2.ITEMS_PER_BOOK:
        raise RuntimeError(f"pg{bid}: only {len(chosen)} cloze items built (need {gsv2.ITEMS_PER_BOOK})")
    return chosen, ctx


def make_distractors(ctx, c, idx: int, tok):
    """Balanced distractors: exactly one each of frame / frequency / entity, token-length matched."""
    rng = random.Random(f"{gsv2.SEED}:mc:{ctx['bid']}:{idx}")
    gold, tl = c["gold"], c["tl"]
    pw_list = gs.words_lower(c["prompt"])
    pw = set(pw_list)
    frame_pool = _frame_pool(ctx, pw_list, gold, tl)
    freq_pool = _freq_pool(ctx, pw_list, gold, tl)
    ent_pool = _entity_pool(ctx, c["pid"], c["prompt"], pw_list, gold, tl, tok)
    if not (frame_pool and freq_pool and ent_pool):
        raise RuntimeError(f"missing distractor pool for {c['gold']} (pg{ctx['bid']})")

    def pick_text(pool, used_ids, lower_used):
        for _ in range(400):
            w = rng.choice(pool)
            if w.lower() in lower_used:
                continue
            wid = ctx["ids"].get(w) or tuple(tok.encode(" " + w, add_special_tokens=False).ids)
            if len(wid) != tl or tuple(wid) in used_ids:
                continue
            if not _fast_boundary(c["pid"], c["prompt"], tuple(wid), w, tok):
                continue
            return w, tuple(wid)
        # deterministic exhaustive fallback
        for w in pool:
            if w.lower() in lower_used:
                continue
            wid = ctx["ids"].get(w) or tuple(tok.encode(" " + w, add_special_tokens=False).ids)
            if len(wid) == tl and tuple(wid) not in used_ids and _fast_boundary(c["pid"], c["prompt"], tuple(wid), w, tok):
                return w, tuple(wid)
        raise RuntimeError(f"could not draw distractor from pool for {gold}")

    gold_ids = tuple(c["aid"])
    used_ids = {gold_ids}
    lower_used = {gold}
    frame_w, frame_ids = pick_text(frame_pool, used_ids, lower_used)
    used_ids.add(frame_ids); lower_used.add(frame_w.lower())
    freq_w, freq_ids = pick_text(freq_pool, used_ids, lower_used)
    used_ids.add(freq_ids); lower_used.add(freq_w.lower())
    ent_w, ent_ids = pick_text(ent_pool, used_ids, lower_used)
    opts = [(" " + gold, "gold"), (" " + frame_w, "same_left_word_frame"),
            (" " + freq_w, "frequency_matched"), (" " + ent_w, "entity_name_swap")]
    order = list(range(4))
    rng.shuffle(order)
    cands = [opts[k][0] for k in order]
    types = [opts[k][1] for k in order]
    ans_idx = order.index(0)
    return cands, int(ans_idx), types


# ------------------------------------------------------------------ build all

def build_all():
    tok = gs.get_tokenizer()
    token_counts = train_token_counts()
    used_golds: set = set()
    tasks = []
    per_book = {}
    answer_len_hist = {}
    distractor_balance = {t: 0 for t in gsv2.DISTRACTOR_TYPES}
    template_counts = {t: 0 for t in gsv2.TEMPLATE_LABELS}
    paraphrase_items = 0
    for bid in gsv2.BOOK_IDS:
        chosen, ctx = select_book_items(bid, tok, token_counts, used_golds)
        n_mc = 0
        n_tl = {1: 0, 2: 0, 3: 0}
        for i, c in enumerate(chosen):
            base_id = f"gs2:{bid}:{i:03d}"
            sent_hash = gs.sha256_text(c["sentence"])[:16]
            tl = c["tl"]
            answer_len_hist[str(tl)] = answer_len_hist.get(str(tl), 0) + 1
            n_tl[tl] = n_tl.get(tl, 0) + 1
            tasks.append({
                "id": f"cloze_open:{base_id}", "family": "cloze_open", "split": "unseen_books",
                "book": f"pg{bid}", "item_id": base_id,
                "prompt": c["prompt"], "answer": c["answer"],
                "answer_text": c["gold"], "prompt_tokens": len(c["pid"]),
                "answer_tokens": tl,
                "meta": {"sentence_sha1": sent_hash, "sentence": c["sentence"],
                         "target_word": c["gold"], "prev_sentence_used": bool(c["prev_used"])},
            })
            cands, ans_idx, types = make_distractors(ctx, c, i, tok)
            for t in types:
                if t != "gold":
                    distractor_balance[t] = distractor_balance.get(t, 0) + 1
            tasks.append({
                "id": f"cloze_mc:{base_id}", "family": "cloze_mc", "split": "unseen_books",
                "book": f"pg{bid}", "item_id": base_id,
                "prompt": c["prompt"], "candidates": cands, "answer": ans_idx,
                "answer_text": c["gold"], "prompt_tokens": len(c["pid"]),
                "answer_tokens": tl,
                "meta": {"sentence_sha1": sent_hash, "target_word": c["gold"],
                         "distractor_source": "balanced_3type",
                         "distractor_types_by_option": types,
                         "distractor_types": list(gsv2.DISTRACTOR_TYPES)},
            })
            n_mc += 1
        # paraphrase: first 12 chosen items that fit the next pre-registered template pair
        pp_selected = []
        for c in chosen:
            if len(pp_selected) >= gsv2.PARAPHRASE_ITEMS_PER_BOOK:
                break
            pair = gsv2.TEMPLATE_PAIRS[len(pp_selected) % len(gsv2.TEMPLATE_PAIRS)]
            fits = True
            wrapped = []
            for label in pair:
                tpl = gsv2.TEMPLATES[label]
                pprompt = tpl.format(prefix=c["prompt"])
                ok, ppid, paid = gs.boundary_exact(pprompt, c["answer"])
                if (not ok or len(ppid) > gsv2.PROMPT_MAX_TOKENS
                        or len(ppid) + len(paid) > gsv2.LM_CTX - 4
                        or re.search(rf"\b{re.escape(c['gold'])}\b", pprompt.lower())):
                    fits = False
                    break
                wrapped.append((label, tpl, pprompt, ppid, paid))
            if not fits:
                continue
            pp_selected.append((c, pair, wrapped))
        if len(pp_selected) < gsv2.PARAPHRASE_ITEMS_PER_BOOK:
            raise RuntimeError(f"pg{bid}: only {len(pp_selected)} paraphrase items fit")
        for c, pair, wrapped in pp_selected:
            base_id = next(t["item_id"] for t in tasks
                           if t["family"] == "cloze_open" and t["book"] == f"pg{bid}"
                           and t["meta"]["target_word"] == c["gold"])
            sent_hash = gs.sha256_text(c["sentence"])[:16]
            paraphrase_items += 1
            for label, tpl, pprompt, ppid, paid in wrapped:
                template_counts[label] = template_counts.get(label, 0) + 1
                tasks.append({
                    "id": f"paraphrase{label}:{base_id}", "family": "paraphrase",
                    "variant": label, "split": "unseen_books", "book": f"pg{bid}",
                    "item_id": base_id, "prompt": pprompt, "answer": c["answer"],
                    "answer_text": c["gold"], "prompt_tokens": len(ppid),
                    "answer_tokens": len(paid),
                    "meta": {"sentence_sha1": sent_hash, "template": tpl,
                             "template_label": label, "target_word": c["gold"],
                             "template_pair": list(pair)},
                })
        # held-out natural text blocks (2 x 1024 tokens from the middle of the book)
        ids = ctx["raw_ids"]
        n = len(ids)
        center = n // 2
        start0 = max(0, (center // gsv2.LM_BLOCK_TOKENS) * gsv2.LM_BLOCK_TOKENS)
        for b in range(gsv2.LM_BLOCKS_PER_BOOK):
            st = start0 + b * gsv2.LM_BLOCK_TOKENS
            if st + gsv2.LM_BLOCK_TOKENS > n:
                st = max(0, n - gsv2.LM_BLOCK_TOKENS - b * gsv2.LM_BLOCK_TOKENS)
            block = [int(x) for x in ids[st:st + gsv2.LM_BLOCK_TOKENS]]
            if len(block) != gsv2.LM_BLOCK_TOKENS:
                raise RuntimeError(f"pg{bid}: cannot take lm block {b}")
            tasks.append({
                "id": f"lm_block:pg{bid}:{b}", "family": "lm_block", "split": "unseen_books",
                "book": f"pg{bid}", "block_index": b, "token_start": int(st),
                "ids": block, "n_tokens": len(block),
                "meta": {"preview": gs.decode(block[:24])},
            })
        per_book[f"pg{bid}"] = {"cloze_open": n_mc, "cloze_mc": n_mc,
                                "paraphrase": len(pp_selected) * gsv2.PARAPHRASE_TEMPLATES_PER_ITEM,
                                "lm_block": gsv2.LM_BLOCKS_PER_BOOK,
                                "answer_token_len_hist": {str(k): v for k, v in n_tl.items() if v}}
    counts = {}
    for t in tasks:
        counts[t["family"]] = counts.get(t["family"], 0) + 1
    extras = {
        "per_book": per_book,
        "answer_token_len_hist": {k: answer_len_hist[k] for k in sorted(answer_len_hist, key=int)},
        "multi_token_spans": sum(v for k, v in answer_len_hist.items() if int(k) >= 2),
        "distractor_balance": distractor_balance,
        "template_counts": template_counts,
        "paraphrase_items": paraphrase_items,
    }
    if extras["multi_token_spans"] < gsv2.MIN_MULTI_TOKEN_SPANS:
        raise RuntimeError(f"only {extras['multi_token_spans']} multi-token spans (< {gsv2.MIN_MULTI_TOKEN_SPANS})")
    return tasks, counts, extras


# -------------------------------------------------------------- leakage

def leakage_report(max_windows_per_chunk: int = 400_000, k: int = 16):
    """16-token shingle overlap of the v2 books vs corpus_v2 v2_16k train+val+stream (same method as v1)."""
    weights = np.random.default_rng(gsv2.SEED).integers(1, 2 ** 62, size=k, dtype=np.uint64) | np.uint64(1)

    def win_hashes(ids_arr):
        ids64 = np.asarray(ids_arr).astype(np.uint64)
        if len(ids64) < k:
            return np.zeros(0, dtype=np.uint64)
        sw = np.lib.stride_tricks.sliding_window_view(ids64, k)
        out = []
        for i in range(0, len(sw), max_windows_per_chunk):
            chunk = sw[i:i + max_windows_per_chunk]
            out.append((chunk * weights).sum(axis=1, dtype=np.uint64))
        return np.concatenate(out)

    train = np.memmap(gsv2.TRAIN_BIN, dtype=np.uint16, mode="r")
    parts = [win_hashes(np.asarray(train))]
    if gsv2.VAL_BIN.exists():
        parts.append(win_hashes(np.asarray(np.memmap(gsv2.VAL_BIN, dtype=np.uint16, mode="r"))))
    if gsv2.STREAM_DIR.exists():
        for p in sorted(gsv2.STREAM_DIR.glob("*.bin")):
            parts.append(win_hashes(np.asarray(np.memmap(p, dtype=np.uint16, mode="r"))))
    corpus = np.concatenate(parts)
    corpus.sort()
    split_files = [gsv2.TRAIN_BIN, gsv2.VAL_BIN] + sorted(gsv2.STREAM_DIR.glob("*.bin")) if gsv2.STREAM_DIR.exists() else [gsv2.TRAIN_BIN, gsv2.VAL_BIN]
    rep = {"method": "16-token shingle 64-bit polynomial hash overlap vs corpus_v2 v2_16k train+val+stream",
           "corpus_tokens": int(sum(len(np.memmap(p, dtype=np.uint16, mode="r")) for p in split_files if p.exists())),
           "corpus_windows": int(len(corpus)), "books": {}}
    tot = 0
    hit = 0
    for bid in gsv2.BOOK_IDS:
        _t, ids = gsv2.load_book(bid)
        h = win_hashes(ids)
        idx = np.searchsorted(corpus, h)
        idx = np.minimum(idx, len(corpus) - 1)
        found = int(np.sum(corpus[idx] == h))
        rep["books"][f"pg{bid}"] = {"windows": int(len(h)), "matched": found,
                                    "rate": round(found / max(len(h), 1), 6)}
        tot += len(h)
        hit += found
    rep["total_windows"] = int(tot)
    rep["matched"] = int(hit)
    rep["rate"] = round(hit / max(tot, 1), 6)
    return rep


def book_manifest():
    from corpus_v2 import clean_book
    out = []
    for bid in gsv2.BOOK_IDS:
        p = gsv2.book_paths(bid)["raw"]
        raw = p.read_text(encoding="utf-8", errors="ignore")
        text, title, marked = clean_book(raw)
        _t, ids = gsv2.load_book(bid)
        m = gsv2.BOOK_META[bid]
        if len(text) < 15000:
            raise RuntimeError(f"pg{bid}: clean text too short ({len(text)} chars)")
        out.append({
            "id": bid, "book": f"pg{bid}", "title": m["title"], "author": m["author"],
            "genre": m["genre"], "url": gsv2.BOOK_URL.format(bid=bid), "clean_title": title,
            "raw_sha256": gs.sha256_file(p), "clean_sha256": gs.sha256_text(text),
            "clean_chars": len(text), "tokens": int(len(ids)), "pg_markers": bool(marked),
        })
    return out


# --------------------------------------------------------------- protocol

V1_FROZEN_FILES = {
    "general_semantics_tasks.jsonl": "d427378d7d3525d5145d4fb91984acab7837e7a4a6f578b94b44c7b19ce0195c",
    "general_semantics_tasks.meta.json": "0ccb720b4228de6071fd83183b55c3118f5f26868d7cb1c58f02adf67b70888b",
    "general_semantics_baseline_results.json": "45856e758898c01f3c14eeaae055d0744a0b2f6e2dd89f14caaba9a3a9953c89",
    "general_semantics_protocol.md": "64b0a3ac2fd89e10a0dabb406690b582a35094614d30617708336266de37c4f0",
    "general_semantics.py": "c09fdc3fdd79b2cfb91b70ba889a862f79d81a707b041d5da186ea8f53deeeac",
    "build_general_semantics.py": "4af57596feaf4ca24f3f801804d01b4fa986f78a9f9fe6588bbf390c455023e7",
    "eval_general_semantics.py": "acc988598188612a43dbe501b2e74ed321b866ef1ebc70136db5832168254583",
    "configs/general_semantics_suite.json": "f784d77c5f83dc363cac9c1f3ccce8ed4d5a4f902afcf08f25e47196f2793946",
    "tests/test_general_semantics.py": "d089163c8be58e9ef46bee3fc1030a933bc9bc5701e2d5d5a97a5829c9466f95",
}


def protocol_config(books, counts, extras, leakage, unseen_info):
    return {
        "suite": gsv2.SUITE_NAME,
        "version": 2,
        "blind_freeze": True,
        "seed": gsv2.SEED,
        "seeds": {
            "global": gsv2.SEED,
            "selection": "f'{SEED}:select:{book_id}'",
            "distractors": "f'{SEED}:mc:{book_id}:{item_index}'",
            "note_controls": "f'{SEED}:shuffle:{task_id}' / f'{SEED}:wrongbook:{task_id}'",
        },
        "tokenizer": {"path": "corpus_v2/bpe_16k.json", "sha256": gs.sha256_file(gsv2.TOKENIZER_PATH),
                      "vocab_size": gs.VOCAB_SIZE},
        "cortex_checkpoint": {"path": str(gsv2.CHECKPOINT.relative_to(ROOT)),
                              "sha256": gs.sha256_file(gsv2.CHECKPOINT)},
        "unseen_split": {
            "description": "12 English Project Gutenberg books downloaded fresh for suite v2 "
                           "(fiction + non-fiction/essay/science + drama); none of their ids appear in "
                           "corpus_v2 (train/val/stream), data/gutenberg_raw, v1's six books, or any memory store.",
            "verification": unseen_info,
            "books": books,
            "v1_books_note": "suite v1 books pg24/82/121/144/62/165 remain frozen and are excluded from v2.",
        },
        "task_params": {
            "items_per_book": gsv2.ITEMS_PER_BOOK,
            "paraphrase_items_per_book": gsv2.PARAPHRASE_ITEMS_PER_BOOK,
            "paraphrase_templates_per_item": gsv2.PARAPHRASE_TEMPLATES_PER_ITEM,
            "multi_token_quota_per_book": gsv2.MULTI_TOKEN_QUOTA_PER_BOOK,
            "min_multi_token_spans": gsv2.MIN_MULTI_TOKEN_SPANS,
            "lm_block_tokens": gsv2.LM_BLOCK_TOKENS, "lm_blocks_per_book": gsv2.LM_BLOCKS_PER_BOOK,
            "lm_ctx": gsv2.LM_CTX, "prompt_max_tokens": gsv2.PROMPT_MAX_TOKENS,
            "min_prompt_tokens": gsv2.MIN_PROMPT_TOKENS, "max_answer_tokens": gsv2.MAX_ANSWER_TOKENS,
            "min_word_len": gsv2.MIN_WORD_LEN,
            "selection": "deterministic per-book RNG f'{SEED}:select:{book_id}'; target content words "
                         "lowercase ASCII alpha >=5 chars not in STOP and not any template word; unique "
                         "gold word across the whole suite (432/432); prompt >=6 words before blank "
                         "(previous sentence prepended if shorter), never contains gold; token-exact "
                         "boundary + contiguous-in-book check; each selected item must allow at least one "
                         "distractor of each pre-registered type (same_left_word_frame, frequency_matched, "
                         "entity_name_swap); up to 8 multi-token (2-3 BPE token) spans selected first per book",
            "paraphrase_templates": gsv2.TEMPLATES,
            "paraphrase_template_pairs": [list(p) for p in gsv2.TEMPLATE_PAIRS],
            "distractor_rules": {
                "same_left_word_frame": "lowercase content word following the same left word elsewhere in the same unseen book; same continuation token length; not in prompt",
                "frequency_matched": "lowercase content word from the same unseen book with corpus_v2/v2_16k/train.bin first-token frequency within factor 2 of gold after +1 smoothing (|log2((c+1)/(g+1))| <= 1); same token length; not in prompt",
                "entity_name_swap": "capitalized proper-name-like token from the same unseen book (appears capitalized only, not lowercase elsewhere; not STOP); same continuation token length with leading space; boundary-exact with prompt; not in prompt",
                "balance": "every cloze_mc item has exactly one distractor of each type (4 options = gold + frame + frequency + entity); option order shuffled by per-item RNG",
            },
            "caveats": [
                "paraphrase = question-wrapper rewordings of the same cloze targets (6 templates, 2 per item), not synonym paraphrase or reading-comprehension QA;",
                "natural cloze = next-word prediction in held-out prose, no world-knowledge or multi-hop items;",
                "entity_name_swap distractors are surface-capitalized names (case can act as a cue); report per-type diagnostics as exploratory;",
                "leakage is 16-token shingle hash overlap; shorter shared phrases/quotations may still overlap;",
            ],
        },
        "families": {
            "cloze_open": {"n": counts.get("cloze_open", 0),
                           "answers": "arbitrary 1-3 BPE token spans; unique gold word per item/suite; "
                                      f"multi-token spans: {extras['multi_token_spans']}",
                           "answer_token_len_hist": extras["answer_token_len_hist"],
                           "metrics": ["span_exact_top1 (PRIMARY)", "first_token_top1", "nll_per_token (SECONDARY)"]},
            "cloze_mc": {"n": counts.get("cloze_mc", 0),
                         "answers": "4 options (gold + one distractor of each type: same_left_word_frame, "
                                    "frequency_matched, entity_name_swap), same continuation token length, "
                                    "same unseen book, none in prompt",
                         "distractor_balance": extras["distractor_balance"],
                         "metrics": ["accuracy (length-normalised logprob argmax) (PRIMARY)", "nll_per_token (SECONDARY)"]},
            "paraphrase": {"n": counts.get("paraphrase", 0),
                           "answers": f"{extras['paraphrase_items']} items x 2 templates from 6 pre-registered "
                                      "templates (T1..T6, distinct from v1 A/B)",
                           "template_counts": extras["template_counts"],
                           "metrics": ["span_exact_top1 (SECONDARY)", "nll_per_token", "per-template accuracy", "template agreement"]},
            "lm_block": {"n": counts.get("lm_block", 0),
                         "answers": "contiguous 1024-token mid-book blocks scored in 256-token windows",
                         "metrics": ["bpb (SECONDARY)", "nll_per_token", "top1"]},
        },
        "baselines": {
            "base_lm": "16k GELU cortex (runs/abl_16k_fullkv_gelu_full/best.pt, auto sleep LoRA), "
                       "no memory; context = last <=255 tokens (== last-256 truncated for this ctx-256 model)",
            "bigram": "interpolated Witten-Bell token bigram fit on the first 12M tokens of corpus_v2/v2_16k/train.bin",
            "trigram": "interpolated Witten-Bell token trigram fit on the same 12M train tokens",
            "bm25_note": "BM25 over the same book's other sentences; task sentence and any sentence containing "
                         "the gold word excluded (v1-style note-exclusion rule); top-1 sentence prepended in note slot",
            "shuffled_memory": "same prepend slot filled with a deterministic random sentence from a different "
                               "unseen book (gold-word sentences excluded)",
            "wrong_book_note": "same prepend slot filled with top-1 BM25 sentence retrieved from a deterministic "
                               "different unseen book (gold-word sentences excluded); content-specific control",
            "null_control": "base_lm (no memory slot) plus any memory mechanism's own zero/ablated state",
            "oracle_context": "fill-in-the-blank pseudo-likelihood ceiling: logP(gold|prompt) + logP(sentence_suffix|prompt+gold) "
                              "on MC candidates (right-context oracle; open family reports gold pseudo-NLL only)",
        },
        "primary_metrics": {
            "cloze_open": "span_exact_top1 (open-vocabulary, exact gold span match)",
            "cloze_mc": "accuracy (argmax length-normalised logprob over 4 same-token-length options)",
        },
        "secondary_metrics": {
            "nll_per_token": "token NLL/token on gold answers (cloze_open, cloze_mc gold option, paraphrase, lm_block)",
            "paraphrase_top1": "span_exact_top1 on paraphrase tasks",
            "lm_block_bpb": "bits per byte on lm_block",
            "diagnostics": "first_token_top1, per-book, per-template, per-distractor-type (exploratory)",
        },
        "stats": ["wilson_95", "mde_pp_approx (2.8*sqrt(2p(1-p)/n))",
                  "book_cluster_bootstrap_2000 paired diff CI vs base_lm", "exact McNemar p vs base_lm",
                  "paired diff CI and NLL-delta CI vs each control (shuffled_memory, wrong_book_note, null/base)"],
        "mde_table": gsv2.mde_table(),
        "multiple_comparison": (
            "Two co-primary endpoints (cloze_open span_exact_top1 and cloze_mc accuracy). A mechanism that "
            "claims a gain on both must use Holm-Bonferroni correction across the two tests at family-wise "
            "alpha=0.05 (equivalently require each two-sided p <= 0.025); a mechanism with a single "
            "pre-declared target family uses alpha=0.05 on that endpoint. Secondary metrics (NLL/token, "
            "paraphrase top-1, lm_block BPB), per-book, per-template and per-distractor-type slices are "
            "exploratory and are NOT pass criteria. Report every book/template; no per-slice cherry-picking; "
            "all pre-registered families are reported even when null."
        ),
        "success_definition": (
            "For a later mechanism card to PASS on suite v2 it must satisfy ALL of: "
            "(1) top-1 gain over base_lm on a pre-declared primary endpoint with paired book-cluster "
            "bootstrap 95% CI excluding 0 (Holm-corrected if claiming both co-primary endpoints); "
            "(2) NLL/token gain vs base_lm on the same items (mean delta < 0 with book-cluster CI excluding 0); "
            "(3) content-specificity: the gain exceeds matched shuffled_memory, wrong_book_note and null "
            "controls in the same slot (paired top-1 diff CI excluding 0 vs each control and NLL delta vs base "
            "larger than the control's NLL delta); "
            "(4) retention: held-out corpus_v2/v2_16k/val.bin NLL delta <= +0.02 nats/token vs base_lm. "
            "Honest negatives must be reported as null; no mechanism result is part of suite v2 itself."
        ),
        "retention_check": {
            "definition": "held-out val NLL (corpus_v2/v2_16k/val.bin) must not worsen (dNLL <= +0.02) vs base_lm",
            "note": "any future memory-mechanism claim on suite v2 must report val NLL before/after",
        },
        "evaluation_commands": {
            "build_check": "python3.13 build_general_semantics_v2.py --check",
            "baseline_eval": "python3.13 eval_general_semantics_v2.py --families cloze_open,cloze_mc,paraphrase,lm_block --out general_semantics_v2_baseline_results.json",
            "tests": "python3.13 -m unittest tests.test_general_semantics_v2 -v",
            "slow_rebuild_test": "GS_V2_RUN_SLOW=1 python3.13 -m unittest tests.test_general_semantics_v2 -v",
            "v1_untouched_check": "python3.13 build_general_semantics.py --check",
        },
        "blind_freeze": (
            "Suite v2 was frozen before any new mechanism (retrieval readout, paraphrase robustness, reranker, "
            "memory-token bank, semantic memory, consolidation) was evaluated on it. No mechanism code was run "
            "or tuned against v2 tasks; only frozen v1-style baselines may be recorded."
        ),
        "v1_frozen_files_sha256": V1_FROZEN_FILES,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="recompute tasks and compare with frozen file")
    ap.add_argument("--force", action="store_true", help="overwrite frozen artifacts")
    ap.add_argument("--skip-leakage", action="store_true")
    args = ap.parse_args()

    unseen_info = assert_unseen_split()
    dl = ensure_books()
    tasks, counts, extras = build_all()
    payload = "\n".join(json.dumps(t, ensure_ascii=False, sort_keys=False) for t in tasks) + "\n"
    task_sha = gs.sha256_text(payload)
    if args.check:
        frozen_sha = gs.sha256_file(gsv2.TASKS_PATH)
        print(f"[gs2-build] recomputed {len(tasks)} tasks sha={task_sha[:16]} frozen={frozen_sha[:16]}")
        if task_sha != frozen_sha:
            raise SystemExit("DRIFT: general_semantics_v2_tasks.jsonl differs from recomputed tasks")
        meta = json.loads(gsv2.TASKS_META_PATH.read_text(encoding="utf-8"))
        assert meta["tasks_sha256"] == task_sha, "meta sha mismatch"
        print("[gs2-build] OK: frozen v2 tasks reproduce byte-identically")
        return
    if gsv2.TASKS_PATH.exists() and not args.force:
        old = gs.sha256_file(gsv2.TASKS_PATH)
        if old != task_sha:
            raise SystemExit(f"frozen v2 tasks exist with different sha ({old[:12]} vs {task_sha[:12]}); "
                             f"use --check or --force (and bump SUITE_NAME) to rebuild")
        print("[gs2-build] frozen v2 artifacts already up to date")
        return

    books = book_manifest()
    leak = None if args.skip_leakage else leakage_report()
    cfg = protocol_config(books, counts, extras, leak, unseen_info)
    gsv2.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    gsv2.CONFIG_PATH.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    gsv2.TASKS_PATH.write_bytes(payload.encode("utf-8"))
    meta = {
        "suite": gsv2.SUITE_NAME, "version": 2, "blind_freeze": True,
        "tasks_sha256": task_sha,
        "counts": counts, "n_tasks": len(tasks),
        "config_sha256": gs.sha256_file(gsv2.CONFIG_PATH),
        "tokenizer_sha256": gs.sha256_file(gsv2.TOKENIZER_PATH),
        "seed": gsv2.SEED,
        "seeds": cfg["seeds"],
        "books": books,
        "unseen_split_verification": unseen_info,
        "leakage": leak,
        "code_sha256": {"general_semantics_v2.py": gs.sha256_file(ROOT / "general_semantics_v2.py"),
                        "build_general_semantics_v2.py": gs.sha256_file(ROOT / "build_general_semantics_v2.py")},
        "unique_golds": len({t["meta"]["target_word"] for t in tasks if t["family"] == "cloze_open"}),
        "answer_token_len_hist": extras["answer_token_len_hist"],
        "multi_token_spans": extras["multi_token_spans"],
        "distractor_balance": extras["distractor_balance"],
        "template_counts": extras["template_counts"],
        "paraphrase_items": extras["paraphrase_items"],
        "per_book": extras["per_book"],
        "download_methods": {f"pg{k}": v for k, v in dl.items()},
        "v1_frozen_files_sha256": V1_FROZEN_FILES,
        "files_untouched": list(V1_FROZEN_FILES),
    }
    gsv2.TASKS_META_PATH.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[gs2-build] wrote {len(tasks)} tasks {counts} sha={task_sha[:16]}")
    print(f"[gs2-build] unique_golds={meta['unique_golds']} multi_token_spans={meta['multi_token_spans']} "
          f"distractors={meta['distractor_balance']} templates={meta['template_counts']}")
    if leak:
        print(f"[gs2-build] leakage: {leak['matched']}/{leak['total_windows']} 16-token shingles matched "
              f"(rate {leak['rate']})")


if __name__ == "__main__":
    main()
