"""build_general_semantics.py — build/freeze the general-semantics suite v1.

Builds `general_semantics_tasks.jsonl` (+ `.meta.json`, `configs/general_semantics_suite.json`)
from the six frozen unseen Gutenberg books in `data/general_semantics_books/`.

Families (see general_semantics_protocol.md):
  cloze_open   open-vocabulary next-word continuation (arbitrary token/span answers,
               no candidate pool; unique gold word per suite)
  cloze_mc     same items as 4-way choice; distractors from the SAME unseen book's
               vocabulary, token-length matched, never a shared pool
  paraphrase   the same items re-rendered with two unseen question templates (A/B)
  lm_block     contiguous 1024-token held-out natural text blocks for NLL/BPB + top-1

Usage:
  python3.13 build_general_semantics.py            # build; refuses silent drift
  python3.13 build_general_semantics.py --check    # recompute & compare to frozen file
  python3.13 build_general_semantics.py --force    # overwrite frozen artifacts
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import general_semantics as gs

TEMPLATES = {
    "A": ("Question: Which word most naturally completes this passage?\n"
          "Passage: \"{prefix} ____\"\nAnswer:"),
    "B": ("Question: Fill in the missing word in the sentence below.\n"
          "Sentence: \"{prefix} ____\"\nAnswer:"),
}


def ensure_books():
    """Download the six unseen-split raw books if missing; return manifest info."""
    gs.BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    info = {}
    for bid in gs.BOOK_IDS:
        p = gs.book_paths(bid)["raw"]
        if not p.exists() or p.stat().st_size < 5000:
            from corpus_v2 import http_get
            data = http_get(gs.BOOK_URL.format(bid=bid), timeout=60)
            if len(data) < 5000:
                raise RuntimeError(f"download too small for pg{bid}")
            p.write_bytes(data)
        info[bid] = p
    return info


def _book_lower_vocab(text: str, tok, bid: int | None = None):
    """Lowercase alphabetic words in the book grouped by continuation token length."""
    cache = None
    if bid is not None:
        cache = gs.BOOKS_DIR / f"pg{bid}.vocab.json"
        if cache.exists():
            try:
                d = json.loads(cache.read_text(encoding="utf-8"))
                if d.get("text_sha256") == gs.sha256_text(text):
                    return {int(k): v for k, v in d["by_len"].items()}
            except Exception:
                pass
    by_len = {}
    for w in sorted(set(gs.words_lower(text))):
        if not (w.isascii() and w.isalpha() and len(w) >= gs.MIN_WORD_LEN and w not in gs.STOP):
            continue
        tl = len(tok.encode(" " + w, add_special_tokens=False).ids)
        if 1 <= tl <= gs.MAX_ANSWER_TOKENS:
            by_len.setdefault(tl, []).append(w)
    if cache is not None:
        cache.write_text(json.dumps({"text_sha256": gs.sha256_text(text),
                                     "by_len": {str(k): v for k, v in by_len.items()}}), encoding="utf-8")
    return by_len


def _sentence_spans(norm_text: str):
    """Document-order sentence spans (start, end, text) in normalized book text."""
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


def _token_stream(text: str, tok):
    """Normalized text + token ids + token start offsets (for exact token alignment)."""
    norm = re.sub(r"\s+", " ", text)
    enc = tok.encode(norm, add_special_tokens=False)
    nids = np.asarray(enc.ids, dtype=np.uint16)
    starts = np.asarray([o[0] for o in enc.offsets], dtype=np.int64)
    ends = np.asarray([o[1] for o in enc.offsets], dtype=np.int64)
    return norm, nids, starts, ends


def _tok_covering(starts: np.ndarray, pos: int) -> int:
    i = int(np.searchsorted(starts, pos, side="right")) - 1
    return max(i, 0)


def build_book_items(bid: int, tok, rng: random.Random, used_golds: set):
    """Return up to gs.ITEMS_PER_BOOK token-aligned cloze items for one book."""
    text, _raw_ids = gs.load_book(bid)
    norm, nids, starts, ends = _token_stream(text, tok)
    spans = _sentence_spans(norm)
    vocab_by_len = _book_lower_vocab(text, tok, bid)
    # word-level left-frame index: which words follow word a inside this book
    follow = {}
    wseq = gs.words_lower(text)
    for a, b in zip(wseq, wseq[1:]):
        follow.setdefault(a, set()).add(b)
    cands = []
    for si, (sa, sb, s) in enumerate(spans):
        for m in gs.WORD_RE.finditer(s):
            w = m.group(0)
            if not (w.isascii() and w.isalpha()) or not w.islower():
                continue
            g = w.lower()
            if not gs.content_target_ok(g) or g in used_golds:
                continue
            ws, we = sa + m.start(), sa + m.end()
            t_a = _tok_covering(starts, ws)
            if norm[starts[t_a]:ws].strip() != "":
                continue
            t_hi = t_a
            while t_hi < len(nids) - 1 and ends[t_hi] < we:
                t_hi += 1
            if ends[t_hi] != we:
                continue                     # word must end exactly on a token boundary
            if t_hi - t_a + 1 > gs.MAX_ANSWER_TOKENS:
                continue
            # sentence-local prefix word count; prepend previous sentence if short
            sent_words_before = len(gs.WORD_RE.findall(s[:m.start()]))
            p_start = sa
            if sent_words_before < 6:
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
            if answer.strip().lower() != g:
                continue
            if gs.encode(prompt) != pid or gs.encode(answer) != aid:
                continue
            if re.search(rf"\b{re.escape(g)}\b", prompt.lower()):
                continue
            if not (gs.MIN_PROMPT_TOKENS <= len(pid) <= gs.PROMPT_MAX_TOKENS):
                continue
            if len(pid) + len(aid) > gs.LM_CTX - 4:
                continue
            if not gs.contiguous_in_book(nids, pid + aid):
                continue
            cands.append({
                "sentence_idx": si, "sentence": s, "prompt": prompt, "answer": answer,
                "gold": g, "prev_used": p_start != sa, "pid": pid, "aid": aid,
            })
    rng.shuffle(cands)
    chosen = []
    for c in cands:
        if len(chosen) >= gs.ITEMS_PER_BOOK:
            break
        g = c["gold"]
        if g in used_golds:
            continue
        pid, aid = c["pid"], c["aid"]
        tl = len(aid)
        prompt_words_list = gs.words_lower(c["prompt"])
        prompt_words = set(prompt_words_list)
        cond = lambda w: (w != g and w.isascii() and w.isalpha() and w.islower()
                          and len(w) >= gs.MIN_WORD_LEN and w not in gs.STOP
                          and abs(len(w) - len(g)) <= 1 and w not in prompt_words)
        # hard distractors first: words that follow the SAME left word elsewhere in the book
        left = prompt_words_list[-1] if prompt_words_list else ""
        frame_pool = sorted(w for w in follow.get(left, ()) if cond(w))
        if len(frame_pool) >= 3:
            pool = frame_pool
            dsrc = "same_left_word_frame"
        else:
            pool = [w for w in vocab_by_len.get(tl, []) if cond(w)]
            if len(pool) < 6:
                continue
            dsrc = "random_book_vocab"
        distr = []
        tried = set()
        for _ in range(120):
            if len(distr) == 3:
                break
            w = rng.choice(pool)
            if w in tried:
                continue
            tried.add(w)
            if len(tok.encode(" " + w, add_special_tokens=False).ids) != tl:
                continue
            ok, _p, _a = gs.boundary_exact(c["prompt"], " " + w)
            if not ok:
                continue
            distr.append(w)
        if len(distr) < 3:
            continue
        used_golds.add(g)
        c["distractors"] = distr
        c["distractor_source"] = dsrc
        chosen.append(c)
    if len(chosen) < gs.ITEMS_PER_BOOK:
        raise RuntimeError(f"pg{bid}: only {len(chosen)} cloze items built")
    return chosen


def build_all(check_only: bool = False, skip_leakage: bool = False):
    tok = gs.get_tokenizer()
    used_golds: set = set()
    tasks = []
    per_book = {}
    for bid in gs.BOOK_IDS:
        rng = random.Random(f"{gs.SEED}:{bid}")
        chosen = build_book_items(bid, tok, rng, used_golds)
        per_book[bid] = {"cloze_items": len(chosen)}
        text, ids = gs.load_book(bid)
        for i, c in enumerate(chosen):
            base_id = f"gs1:{bid}:{i:03d}"
            sent_hash = gs.sha256_text(c["sentence"])[:16]
            tasks.append({
                "id": f"cloze_open:{base_id}", "family": "cloze_open", "split": "unseen_books",
                "book": f"pg{bid}", "item_id": base_id,
                "prompt": c["prompt"], "answer": c["answer"],
                "answer_text": c["gold"], "prompt_tokens": len(c["pid"]),
                "answer_tokens": len(c["aid"]),
                "meta": {"sentence_sha1": sent_hash, "sentence": c["sentence"],
                         "target_word": c["gold"], "prev_sentence_used": bool(c["prev_used"])},
            })
            opts = [(" " + c["gold"])] + [(" " + d) for d in c["distractors"]]
            order = list(range(4))
            rng.shuffle(order)
            cands = [opts[k] for k in order]
            ans_idx = order.index(0)
            tasks.append({
                "id": f"cloze_mc:{base_id}", "family": "cloze_mc", "split": "unseen_books",
                "book": f"pg{bid}", "item_id": base_id,
                "prompt": c["prompt"], "candidates": cands, "answer": int(ans_idx),
                "answer_text": c["gold"], "prompt_tokens": len(c["pid"]),
                "answer_tokens": len(c["aid"]),
                "meta": {"sentence_sha1": sent_hash, "target_word": c["gold"],
                         "distractor_source": c.get("distractor_source")},
            })
            if i < gs.PARAPHRASE_PER_BOOK:
                for variant, tpl in TEMPLATES.items():
                    pprompt = tpl.format(prefix=c["prompt"])
                    ok, ppid, paid = gs.boundary_exact(pprompt, c["answer"])
                    if not ok or len(ppid) + len(paid) > gs.LM_CTX - 4:
                        raise RuntimeError(f"paraphrase template overflow/invalid for {base_id} {variant}")
                    tasks.append({
                        "id": f"paraphrase{variant}:{base_id}", "family": "paraphrase",
                        "variant": variant, "split": "unseen_books", "book": f"pg{bid}",
                        "item_id": base_id, "prompt": pprompt, "answer": c["answer"],
                        "answer_text": c["gold"], "prompt_tokens": len(ppid),
                        "answer_tokens": len(paid),
                        "meta": {"sentence_sha1": sent_hash, "template": tpl, "target_word": c["gold"]},
                    })
        # held-out natural text blocks (2 x 1024 tokens from the middle of the book)
        n = len(ids)
        center = n // 2
        start0 = max(0, (center // gs.LM_BLOCK_TOKENS) * gs.LM_BLOCK_TOKENS)
        for b in range(gs.LM_BLOCKS_PER_BOOK):
            st = start0 + b * gs.LM_BLOCK_TOKENS
            if st + gs.LM_BLOCK_TOKENS > n:
                st = max(0, n - gs.LM_BLOCK_TOKENS - b * gs.LM_BLOCK_TOKENS)
            block = [int(x) for x in ids[st:st + gs.LM_BLOCK_TOKENS]]
            if len(block) != gs.LM_BLOCK_TOKENS:
                raise RuntimeError(f"pg{bid}: cannot take lm block {b}")
            tasks.append({
                "id": f"lm_block:pg{bid}:{b}", "family": "lm_block", "split": "unseen_books",
                "book": f"pg{bid}", "block_index": b, "token_start": int(st),
                "ids": block, "n_tokens": len(block),
                "meta": {"preview": gs.decode(block[:24])},
            })
    counts = {}
    for t in tasks:
        counts[t["family"]] = counts.get(t["family"], 0) + 1
    return tasks, counts


def leakage_report(max_windows_per_chunk: int = 400_000, k: int = 16):
    """16-token shingle overlap of unseen books vs corpus_v2 v2_16k train+val+stream."""
    weights = np.random.default_rng(gs.SEED).integers(1, 2 ** 62, size=k, dtype=np.uint64) | np.uint64(1)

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

    train = np.memmap(gs.TRAIN_BIN, dtype=np.uint16, mode="r")
    parts = [win_hashes(np.asarray(train))]
    if gs.VAL_BIN.exists():
        parts.append(win_hashes(np.asarray(np.memmap(gs.VAL_BIN, dtype=np.uint16, mode="r"))))
    if gs.STREAM_DIR.exists():
        for p in sorted(gs.STREAM_DIR.glob("*.bin")):
            parts.append(win_hashes(np.asarray(np.memmap(p, dtype=np.uint16, mode="r"))))
    corpus = np.concatenate(parts)
    corpus.sort()
    corpus = corpus[::1]
    rep = {"method": "16-token shingle 64-bit polynomial hash overlap vs corpus_v2 v2_16k train+val+stream",
           "corpus_tokens": int(sum(len(np.memmap(p, dtype=np.uint16, mode='r')) for p in [gs.TRAIN_BIN, gs.VAL_BIN] + sorted(gs.STREAM_DIR.glob('*.bin')) if p.exists())),
           "corpus_windows": int(len(corpus)), "books": {}}
    tot = 0
    hit = 0
    for bid in gs.BOOK_IDS:
        _t, ids = gs.load_book(bid)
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
    for bid in gs.BOOK_IDS:
        p = gs.book_paths(bid)["raw"]
        raw = p.read_text(encoding="utf-8", errors="ignore")
        text, title, marked = clean_book(raw)
        _t, ids = gs.load_book(bid)
        m = gs.BOOK_META[bid]
        out.append({
            "id": bid, "book": f"pg{bid}", "title": m["title"], "author": m["author"],
            "url": gs.BOOK_URL.format(bid=bid), "clean_title": title,
            "raw_sha256": gs.sha256_file(p), "clean_sha256": gs.sha256_text(text),
            "clean_chars": len(text), "tokens": int(len(ids)), "pg_markers": bool(marked),
        })
    return out


def protocol_config(books, counts):
    return {
        "suite": gs.SUITE_NAME,
        "version": 1,
        "seed": gs.SEED,
        "tokenizer": {"path": "corpus_v2/bpe_16k.json", "sha256": gs.sha256_file(gs.TOKENIZER_PATH),
                      "vocab_size": gs.VOCAB_SIZE},
        "cortex_checkpoint": {"path": str(gs.CHECKPOINT.relative_to(ROOT)),
                              "sha256": gs.sha256_file(gs.CHECKPOINT)},
        "unseen_split": {
            "description": "6 English Project Gutenberg books downloaded fresh for this suite; none of "
                           "their ids appear in corpus_v2 (train/val/stream) or data/gutenberg_raw.",
            "requested_ids_in_train_split": [11, 16, 35, 41, 46, 55],
            "requested_ids_note": "pg11/16/35/41/46/55 are all in the corpus_v2 TRAIN split of the 16k "
                                  "cortex, so they are NOT held out; a fresh unseen split was used instead.",
            "books": books,
        },
        "task_params": {
            "items_per_book": gs.ITEMS_PER_BOOK, "paraphrase_per_book": gs.PARAPHRASE_PER_BOOK,
            "lm_block_tokens": gs.LM_BLOCK_TOKENS, "lm_blocks_per_book": gs.LM_BLOCKS_PER_BOOK,
            "lm_ctx": gs.LM_CTX, "prompt_max_tokens": gs.PROMPT_MAX_TOKENS,
            "min_prompt_tokens": gs.MIN_PROMPT_TOKENS, "max_answer_tokens": gs.MAX_ANSWER_TOKENS,
            "min_word_len": gs.MIN_WORD_LEN,
            "selection": "deterministic per-book RNG seeded f'{SEED}:{book_id}'; target content words "
                         "lowercase ASCII alpha >=5 chars not in STOP; unique gold word across the suite; "
                         "prompt must contain >=6 words, never contain the gold word; token-exact "
                         "boundary + contiguous-in-book check",
            "paraphrase_templates": TEMPLATES,
            "caveats": [
                "paraphrase split = two UNSEEN question-wrapper rewordings of the same cloze targets "
                "(template robustness), not synonym paraphrase and not a reading-comprehension QA set;",
                "natural cloze is next-word prediction in held-out prose (no world-knowledge or "
                "multi-hop reasoning items);",
                "in-store memorisation must be reported separately (books read/written vs not).",
            ],
        },
        "families": {
            "cloze_open": {"n": counts.get("cloze_open", 0),
                           "answers": "arbitrary token spans (1-3 BPE tokens, unique gold word per suite)",
                           "metrics": ["nll_per_token", "first_token_top1", "span_exact_top1"]},
            "cloze_mc": {"n": counts.get("cloze_mc", 0),
                         "answers": "4 candidates; gold + 3 distractors from the SAME unseen book vocab, "
                                    "continuation-token-length matched, char length +-1, none in prompt; "
                                    "prefer distractors that follow the SAME left word elsewhere in the book "
                                    "(same_left_word_frame), else random book vocab (distractor_source meta)",
                         "metrics": ["accuracy (length-normalised logprob argmax)", "nll_per_token"]},
            "paraphrase": {"n": counts.get("paraphrase", 0),
                           "answers": "same gold span as cloze_open, rendered under template A/B",
                           "metrics": ["nll_per_token", "first_token_top1", "span_exact_top1", "A/B agreement"]},
            "lm_block": {"n": counts.get("lm_block", 0),
                         "answers": "contiguous 1024-token mid-book blocks scored in 256-token windows",
                         "metrics": ["bpb (nats/token / bytes/token / ln2)", "nll_per_token", "top1"]},
        },
        "baselines": {
            "base_lm": "16k GELU cortex (runs/abl_16k_fullkv_gelu_full/best.pt, auto sleep LoRA), "
                       "no memory; context = last <=255 tokens (== last-256 truncated for this ctx-256 model)",
            "bigram": "interpolated Witten-Bell token bigram fit on corpus_v2/v2_16k/train.bin (12M tokens)",
            "trigram": "interpolated Witten-Bell token trigram fit on the same 12M train tokens",
            "bm25_note": "BM25 over the same book's other sentences (task sentence and any sentence "
                         "containing the gold word excluded), top-1 sentence prepended as a note",
            "shuffled_memory": "same prepend slot filled with a deterministic random sentence from a "
                               "different unseen book (distractor-memory control)",
            "oracle_context": "pseudo-likelihood ceiling for fill-in-the-blank: "
                              "logP(gold|prompt) + logP(sentence_suffix|prompt+gold) on MC candidates "
                              "(right-context oracle; open-family reports gold pseudo-NLL only)",
        },
        "stats": ["wilson_95", "mde_pp_approx (2.8*sqrt(2p(1-p)/n))",
                  "book_cluster_bootstrap_2000 paired diff CI vs base_lm", "exact McNemar p vs base_lm",
                  "per-task ceiling = oracle_context correctness (MC) + oracle_headroom_vs_base"],
        "legacy_frozen_baseline": {
            "suite": "x10 corrected natural cloze v3 (eval_x10_tasks.jsonl, stream_clean 280)",
            "files_untouched": ["eval_x10_tasks.jsonl", "eval_x10_tasks.meta.json",
                                "configs/x10_eval_splits.json", "memory_x10_results.json", "x10_gate_results.json"],
            "recorded_reference": {
                "source": "council/runs/2026-12-22_root_x10/BUILD3.md",
                "split": "stream_clean", "n": 280,
                "base_k": 158, "base": 0.5643,
                "mem_gated_k": 158, "mem_gated": 0.5643, "ungated_k": 158,
                "lobo_k": 156, "lobo": 0.5571, "changed": 11, "flips_up": 3, "flips_down": 3,
                "mcnemar_p": 1.0, "paired_diff_ci": [-0.0143, 0.0143],
                "unseen_split": {"base_k": 92, "gated_k": 93, "n": 180},
                "verdict": "NULL: corrected 10x natural cloze gated == base (158/280), p=1.0",
            },
        },
        "retention_check": {
            "definition": "held-out val NLL (corpus_v2/v2_16k/val.bin) must not worsen (dNLL <= +0.02)",
            "note": "any future memory-mechanism claim on this suite must report val BPB/NLL before/after",
        },
        "success_definition": "material top-1 AND NLL gain over base_lm (truncated) on this suite "
                              "with held-out val retention unchanged; honest negatives must be reported as such",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="recompute tasks and compare with frozen file")
    ap.add_argument("--force", action="store_true", help="overwrite frozen artifacts")
    ap.add_argument("--skip-leakage", action="store_true")
    args = ap.parse_args()

    ensure_books()
    tasks, counts = build_all(check_only=args.check)
    payload = "\n".join(json.dumps(t, ensure_ascii=False, sort_keys=False) for t in tasks) + "\n"
    task_sha = gs.sha256_text(payload)
    if args.check:
        frozen_sha = gs.sha256_file(gs.TASKS_PATH)
        print(f"[gs-build] recomputed {len(tasks)} tasks sha={task_sha[:16]} frozen={frozen_sha[:16]}")
        if task_sha != frozen_sha:
            raise SystemExit("DRIFT: general_semantics_tasks.jsonl differs from recomputed tasks")
        meta = json.loads(gs.TASKS_META_PATH.read_text(encoding="utf-8"))
        assert meta["tasks_sha256"] == task_sha, "meta sha mismatch"
        print("[gs-build] OK: frozen tasks reproduce byte-identically")
        return
    if gs.TASKS_PATH.exists() and not args.force:
        old = gs.sha256_file(gs.TASKS_PATH)
        if old != task_sha:
            raise SystemExit(f"frozen tasks exist with different sha ({old[:12]} vs {task_sha[:12]}); "
                             f"use --check to inspect or --force (and bump SUITE_NAME) to rebuild")
        print("[gs-build] frozen artifacts already up to date")
        return

    books = book_manifest()
    cfg = protocol_config(books, counts)
    gs.CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    gs.CONFIG_PATH.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    gs.TASKS_PATH.write_bytes(payload.encode("utf-8"))
    leak = None if args.skip_leakage else leakage_report()
    meta = {
        "suite": gs.SUITE_NAME, "tasks_sha256": task_sha,
        "counts": counts, "n_tasks": len(tasks),
        "config_sha256": gs.sha256_file(gs.CONFIG_PATH),
        "tokenizer_sha256": gs.sha256_file(gs.TOKENIZER_PATH),
        "books": books,
        "leakage": leak,
        "code_sha256": {"general_semantics.py": gs.sha256_file(ROOT / "general_semantics.py"),
                        "build_general_semantics.py": gs.sha256_file(ROOT / "build_general_semantics.py")},
        "unique_golds": len({t["meta"]["target_word"] for t in tasks if t["family"] == "cloze_open"}),
        "files_untouched": ["eval_x10_tasks.jsonl", "eval_x10_tasks.meta.json", "configs/x10_eval_splits.json"],
    }
    gs.TASKS_META_PATH.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[gs-build] wrote {len(tasks)} tasks {counts} sha={task_sha[:16]}")
    if leak:
        print(f"[gs-build] leakage: {leak['matched']}/{leak['total_windows']} 16-token shingles matched "
              f"(rate {leak['rate']})")


if __name__ == "__main__":
    main()
