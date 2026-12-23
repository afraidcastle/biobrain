"""working_memory_eval.py — honest held-out benchmark for parameter-free WM.

Builds a deterministic synthetic long-context (>=600-token) reading benchmark
from public-domain Gutenberg books that are excluded from the 10x memory root,
the x10 eval splits, and the gate calibration books.  Facts are planted early
(>300 tokens back), beyond the cortex's 256-token window, amid real book text.

Task families (all 4-way masked-word scoring at the query's ?):
  - single: one planted fact, 4 candidate words (3 absent from the fact)
  - hard:   four same-object facts with different names/places; candidates are
            the four planted places (selectivity / distractor pressure)
  - multihop: two planted facts far apart; both are needed to answer

Policies compared (same model, no new weights):
  - truncated_ctx256 : raw context + query; model sees only last 256 tokens
  - no_note          : query template without any context/note
  - decoy            : same BM25 buffer mechanism over an unrelated book window
  - recent           : recency-only rolling working-memory buffer
  - salient          : query-independent static-salience buffer
  - bm25             : query-conditioned retrieval into the bounded buffer

Also verifies KVCache equivalence on the real checkpoint and times greedy
generation with/without the cache.  No benchmark/store artifacts are modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from train_cortex import load_checkpoint
from working_memory import (
    TEMPLATES,
    KVCache,
    WorkingMemoryBuffer,
    cached_generate,
    cached_hidden_logits,
    evidence_aligned_query,
    evidence_copy_index,
    make_memory_prompt,
)

TOK_PATH = ROOT / "corpus_v2/bpe_16k.json"
CKPT = ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"
META_PATH = ROOT / "corpus_v2/meta.json"
SPLITS_PATH = ROOT / "configs/x10_eval_splits.json"
OUT_PATH = ROOT / "working_memory_results.json"
TASKS_PATH = ROOT / "working_memory_tasks.jsonl"

# Books disjoint from the 40-doc 10x root + x10 unseen/calibration splits.
DEFAULT_BOOKS = [11, 16, 35, 41, 46, 55]
BUDGET_TOKENS = 56
MAX_NOTES = 3
N_TASKS_PER_BOOK = 10  # 6 single, 2 hard, 2 multihop

# Candidate words must encode to exactly one 16k token with a leading space.
PLACES = ["chest", "box", "drawer", "bag", "room", "gate", "door", "wall",
          "road", "river", "mountain", "village", "castle", "tower", "bridge",
          "garden", "market", "island", "house", "church", "school", "table",
          "chair", "window"]
OBJECTS = ["key", "map", "book", "ring", "coin", "cup", "hat", "coat",
           "letter", "stone", "clock", "lamp", "glass", "ship"]
NAMES = ["Mira", "John", "Mary", "Alice", "Henry", "Clara", "Peter", "Ellen",
         "David", "Sarah", "Anna", "James", "Robert", "Edith", "Frank", "Grace"]


def sha256_file(path):
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_book_text(book_id):
    raw = (ROOT / f"data/gutenberg_raw/pg{book_id}.txt").read_text(
        encoding="utf-8", errors="ignore")
    m = re.search(r"\*\*\* START OF .*?\*\*\*", raw)
    if m:
        raw = raw[m.end():]
    m = re.search(r"\*\*\* END OF .*", raw)
    if m:
        raw = raw[:m.start()]
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


def single_token_ok(tok, word):
    ids = tok.encode(" " + word, add_special_tokens=False).ids
    return len(ids) == 1


def check_candidate_vocab(tok):
    bad = []
    for w in PLACES + OBJECTS:
        if not single_token_ok(tok, w):
            bad.append(w)
    if bad:
        raise RuntimeError(f"candidate words not single-token under 16k BPE: {bad}")
    ids = [tok.encode(" " + w, add_special_tokens=False).ids[0] for w in PLACES + OBJECTS]
    if len(set(ids)) != len(ids):
        raise RuntimeError("candidate word token ids are not unique")


def clean_norm(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _end_sentence_segment(seg):
    s = str(seg or "").strip()
    if not s:
        return ""
    if s[-1] not in ".!?\"'”’":
        s += "."
    return s


def build_context_text(tok, book_ids, start, facts, gaps, tail):
    """Splice facts into real book filler; return text + char spans of facts."""
    cursor = int(start)
    parts = []
    for i, fact in enumerate(facts):
        seg_ids = book_ids[cursor:cursor + int(gaps[i])]
        cursor += len(seg_ids)
        parts.append(_end_sentence_segment(tok.decode([int(x) for x in seg_ids])))
        parts.append(fact)
    seg_ids = book_ids[cursor:cursor + int(tail)]
    parts.append(_end_sentence_segment(tok.decode([int(x) for x in seg_ids])))
    text = re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()
    # locate facts after whitespace collapsing
    exact_spans = []
    search_from = 0
    for fact in facts:
        pos = text.find(fact, search_from)
        if pos < 0:
            pos = text.find(fact)
        if pos < 0:
            raise RuntimeError(f"fact disappeared while assembling context: {fact!r}")
        exact_spans.append((pos, pos + len(fact)))
        search_from = pos + len(fact)
    return text, exact_spans


def make_task(rng, tok, book_id, book_ids, kind, idx):
    if kind == "single":
        name = rng.choice(NAMES)
        obj = rng.choice(OBJECTS)
        gold = rng.choice(PLACES)
        distractors = rng.sample([p for p in PLACES if p != gold], 3)
        cands = [gold] + distractors
        rng.shuffle(cands)
        fact = f"{name}'s {obj} is kept in the {gold}."
        query = f"{name}'s {obj} is kept in the ?"
        facts = [fact]
        gaps = [60 + rng.randrange(25)]
        tail = 660
        gold_facts = [fact]
    elif kind == "hard":
        names = rng.sample(NAMES, 4)
        obj = rng.choice(OBJECTS)
        places = rng.sample(PLACES, 4)
        facts = [f"{names[i]}'s {obj} is kept in the {places[i]}." for i in range(4)]
        t = rng.randrange(4)
        gold = places[t]
        query = f"{names[t]}'s {obj} is kept in the ?"
        cands = list(places)
        rng.shuffle(cands)
        gaps = [60, 60 + rng.randrange(20), 60 + rng.randrange(20), 60 + rng.randrange(20)]
        tail = 360
        gold_facts = [facts[t]]
    elif kind == "multihop":
        name = rng.choice(NAMES)
        obj = rng.choice(OBJECTS)
        gold = rng.choice(PLACES)
        facts = [f"{name} keeps the {obj}.", f"The {obj} opens the {gold}."]
        query = f"{name}'s {obj} opens the ?"
        distractors = rng.sample([p for p in PLACES if p != gold], 3)
        cands = [gold] + distractors
        rng.shuffle(cands)
        gaps = [60 + rng.randrange(20), 90 + rng.randrange(25)]
        tail = 540
        gold_facts = list(facts)
    else:
        raise ValueError(kind)
    answer = cands.index(gold)
    start = rng.randrange(500, max(600, len(book_ids) - 1300))
    context_text, char_spans = build_context_text(tok, book_ids, start, facts, gaps, tail)
    context_ids = tok.encode(context_text, add_special_tokens=False).ids
    fact_token_spans = []
    for a, b in char_spans:
        t0 = len(tok.encode(context_text[:a], add_special_tokens=False).ids)
        t1 = len(tok.encode(context_text[:b], add_special_tokens=False).ids)
        fact_token_spans.append([int(t0), int(t1)])
    cand_ids = [tok.encode(" " + w, add_special_tokens=False).ids[0] for w in cands]
    return {
        "id": f"wm-{book_id}-{idx}",
        "book": int(book_id),
        "kind": kind,
        "context": context_text,
        "context_tokens": int(len(context_ids)),
        "fact_token_spans": fact_token_spans,
        "facts": facts,
        "gold_facts": gold_facts,
        "query": query,
        "query_prefix": query.replace(" ?", ""),
        "candidates": cands,
        "candidate_ids": [int(x) for x in cand_ids],
        "answer": int(answer),
        "gold_word": cands[answer],
        "fact_visible_in_ctx256": None,  # filled per template below
    }


def annotate_truncation_visibility(tasks, tok, ctx=256):
    """Verify every planted fact lies outside the model's last-256 window."""
    direct = ("D", "E")
    for t in tasks:
        visible_any = False
        starts_by_template = {}
        for tmpl in direct:
            q = t["query_prefix"] if tmpl in direct else t["query"]
            prompt = make_memory_prompt(t["context"], q, tmpl)
            ids = tok.encode(prompt, add_special_tokens=False).ids
            win_start = max(0, len(ids) - int(ctx))
            # fact token spans inside the full decoded context-text prompt:
            # locate by tokenizing prefix + context up to fact char offsets.
            spans = []
            for fact in t["gold_facts"]:
                char_pos = t["context"].find(fact)
                pre = TEMPLATES[tmpl][0] + t["context"][:char_pos]
                tok_pos = len(tok.encode(pre, add_special_tokens=False).ids)
                span_len = len(tok.encode(fact, add_special_tokens=False).ids)
                spans.append([tok_pos, tok_pos + span_len])
                if tok_pos + span_len > win_start:
                    visible_any = True
            starts_by_template[tmpl] = {"prompt_tokens": len(ids),
                                        "window_start": int(win_start),
                                        "gold_fact_token_spans": spans}
        t["baseline_windows"] = starts_by_template
        t["fact_visible_in_ctx256"] = bool(visible_any)
    return tasks


def build_tasks(tok, books, per_book=N_TASKS_PER_BOOK, seed=20261223):
    check_candidate_vocab(tok)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    titles = {int(b["id"]): b.get("title", "") for b in meta.get("books", [])}
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    used = set()
    for vals in (splits.get("store_groups") or {}).values():
        used.update(int(x) for x in vals)
    used.update(int(x) for x in (splits.get("unseen_eval_books") or []))
    used.update(int(x) for x in (splits.get("gate_cal_neg_books") or []))
    if set(int(b) for b in books) & used:
        raise RuntimeError(f"requested books overlap x10 root/eval splits: {sorted(set(books) & used)}")
    book_ids_cache = {}
    for b in books:
        txt = load_book_text(int(b))
        ids = [int(x) for x in tok.encode(txt, add_special_tokens=False).ids]
        if len(ids) < 4000:
            raise RuntimeError(f"book pg{b} too short ({len(ids)} tokens)")
        book_ids_cache[int(b)] = ids
    kinds = (["single"] * 6 + ["hard"] * 4)[:per_book]
    # ensure exact counts: default 10 -> 6 single, 2 hard, 2 multihop
    if per_book >= 10:
        kinds = ["single"] * 6 + ["hard"] * 2 + ["multihop"] * 2
        if per_book > 10:
            kinds += (["single"] * round((per_book - 10) * 0.6) +
                      ["multihop"] * round((per_book - 10) * 0.4))[:per_book - 10]
    tasks = []
    for b in books:
        rng = random.Random(int(seed) + 1009 * int(b))
        for i, kind in enumerate(kinds[:per_book]):
            tasks.append(make_task(rng, tok, int(b), book_ids_cache[int(b)], kind, i))
    annotate_truncation_visibility(tasks, tok)
    for t in tasks:
        t["book_title"] = titles.get(int(t["book"]), "")
        t["fact_outside_ctx256"] = not t["fact_visible_in_ctx256"]
    return tasks, book_ids_cache


def decoy_context_for(task, book_ids_cache, books, tok):
    """Unrelated book window for the decoy-buffer control."""
    b = int(task["book"])
    others = [int(x) for x in books if int(x) != b]
    digest = hashlib.sha256(task["id"].encode()).digest()
    h_int = int.from_bytes(digest[:8], "big")
    other = others[h_int % len(others)] if others else b
    ids = book_ids_cache[other]
    start = int.from_bytes(digest[8:16], "big") % max(1, len(ids) - 900)
    seg = ids[start:start + 760]
    return tok.decode([int(x) for x in seg])


def score_prompt(model, tok, prompt, cand_ids, answer, dev, bf16=True,
                 copy_idx=None, copy_bonus=0.0):
    ids = tok.encode(prompt, add_special_tokens=False).ids
    with torch.inference_mode():
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                            enabled=bool(bf16 and dev.type == "cuda")):
            _, logits = model.hidden_logits(ids)
        last = logits[-1].float()
        cand = last[torch.tensor(cand_ids, dtype=torch.long, device=dev)]
        if copy_idx is not None and 0 <= int(copy_idx) < cand.numel():
            cand = cand.clone()
            cand[int(copy_idx)] = cand[int(copy_idx)] + float(copy_bonus)
        pred = int(cand.argmax())
        nll = float(F.cross_entropy(cand.unsqueeze(0),
                                    torch.tensor([int(answer)], dtype=torch.long, device=dev)))
    return pred == int(answer), nll, len(ids)


def summarize(rows):
    if not rows:
        return {"n": 0}
    n = len(rows)
    out = {"n": n,
           "top1": round(sum(int(r["correct"]) for r in rows) / n, 4),
           "nll": round(sum(float(r["nll"]) for r in rows) / n, 4),
           "avg_prompt_tokens": round(sum(int(r["prompt_tokens"]) for r in rows) / n, 2),
           "avg_note_tokens": round(sum(int(r.get("note_tokens", 0)) for r in rows) / n, 2)}
    kinds = sorted({r["kind"] for r in rows})
    out["by_kind"] = {}
    for k in kinds:
        rs = [r for r in rows if r["kind"] == k]
        out["by_kind"][k] = {"n": len(rs),
                             "top1": round(sum(int(r["correct"]) for r in rs) / len(rs), 4),
                             "nll": round(sum(float(r["nll"]) for r in rs) / len(rs), 4)}
    if "gold_in_note" in rows[0]:
        out["gold_in_note_rate"] = round(
            sum(int(r.get("gold_in_note", False)) for r in rows) / n, 4)
    if "aligned_changed" in rows[0]:
        out["aligned_changed_rate"] = round(
            sum(int(r.get("aligned_changed", False)) for r in rows) / n, 4)
    if "copy_used" in rows[0]:
        out["copy_used_rate"] = round(
            sum(int(r.get("copy_used", False)) for r in rows) / n, 4)
    return out


def kv_cache_check(model, tok, dev, prompt_text=None, n_new=24):
    """Equivalence + greedy speed check on the real 16k cortex."""
    if prompt_text is None:
        prompt_text = "The red key is kept in the cedar chest."
    ids = tok.encode(prompt_text, add_special_tokens=False).ids
    # leave room for the new tokens and keep total <= ctx
    if len(ids) + n_new + 2 > model.ctx:
        ids = ids[:max(1, model.ctx - n_new - 2)]
    full_ids = ids + [int(ids[0])] * n_new
    h_full, l_full = model.hidden_logits(full_ids)
    cache = KVCache(model)
    h0, l0 = cached_hidden_logits(model, full_ids[:len(ids)], cache)
    hs, ls = [h0], [l0]
    for t in full_ids[len(ids):]:
        ht, lt = cached_hidden_logits(model, [t], cache)
        hs.append(ht); ls.append(lt)
    h_c = torch.cat(hs, 0)
    l_c = torch.cat(ls, 0)
    diff = float((l_full - l_c).abs().max())

    # greedy match: cached vs naive full-forward generation
    gen_cached = cached_generate(model, ids, max_new_tokens=n_new)
    cur = list(ids)
    gen_naive = []
    for _ in range(n_new):
        _, lg = model.hidden_logits(cur[-model.ctx:])
        t = int(lg[-1].argmax())
        gen_naive.append(t)
        cur.append(t)

    # timed greedy generation (prefill + n_new steps)
    t0 = time.perf_counter()
    _ = cached_generate(model, ids, max_new_tokens=n_new)
    t_cached = time.perf_counter() - t0

    t0 = time.perf_counter()
    cur = list(ids)
    for _ in range(n_new):
        _, lg = model.hidden_logits(cur[-model.ctx:])
        cur.append(int(lg[-1].argmax()))
    t_naive = time.perf_counter() - t0

    return {
        "prompt_tokens": len(ids),
        "n_new_tokens": int(n_new),
        "equivalence_max_abs_logit_diff": diff,
        "greedy_match": bool(gen_cached == gen_naive),
        "cached_seconds": round(t_cached, 4),
        "uncached_seconds": round(t_naive, 4),
        "speedup": round(t_naive / max(t_cached, 1e-9), 2),
        "cached_tokens_per_sec": round((len(ids) + n_new) / max(t_cached, 1e-9), 1),
        "cache_bytes_final": int(cache.nbytes()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--books", default=",".join(map(str, DEFAULT_BOOKS)))
    ap.add_argument("--per-book", type=int, default=N_TASKS_PER_BOOK)
    ap.add_argument("--budget", type=int, default=BUDGET_TOKENS)
    ap.add_argument("--max-notes", type=int, default=MAX_NOTES)
    ap.add_argument("--templates", default="D,E")
    ap.add_argument("--policies", default="truncated_ctx256,no_note,decoy,recent,salient,bm25,bm25_scratchpad,bm25_scratchpad_copy")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N tasks only")
    ap.add_argument("--no-kv", action="store_true")
    ap.add_argument("--lora", default="", help="optional existing LoRA adapter (e.g. memory_conditioned_lora.pt); not trained here")
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--tasks-out", default=str(TASKS_PATH))
    ap.add_argument("--no-write-tasks", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK_PATH))
    books = [int(x) for x in args.books.split(",") if x.strip()]
    tasks, book_ids_cache = build_tasks(tok, books, per_book=int(args.per_book))
    if args.limit:
        tasks = tasks[:int(args.limit)]
    n_invisible = sum(1 for t in tasks if t["fact_outside_ctx256"])
    print(f"[wm] tasks={len(tasks)} books={books} facts_outside_ctx256={n_invisible}/{len(tasks)} "
          f"build={time.time()-t0:.1f}s", flush=True)
    if n_invisible != len(tasks):
        raise RuntimeError("some planted facts fall inside the 256-token baseline window")

    if not args.no_write_tasks:
        tp = Path(args.tasks_out)
        with open(tp, "w", encoding="utf-8") as f:
            for t in tasks:
                out_t = dict(t)
                out_t.pop("book_ids", None)
                f.write(json.dumps(out_t, ensure_ascii=False) + "\n")
        print(f"[wm] wrote {tp}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[wm] loading cortex on {dev}", flush=True)
    model, ck = load_checkpoint(str(CKPT), device=dev)
    for k in ("optimizer", "eval", "config"):
        ck.pop(k, None)
    model.eval()
    lora_info = None
    if args.lora:
        from sleep_cortex import load_lora_own
        lora_path = Path(args.lora)
        if not lora_path.exists():
            raise FileNotFoundError(f"LoRA adapter not found: {lora_path}")
        lmeta = load_lora_own(model, str(lora_path))
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        lora_info = {"path": str(lora_path), "sha256": sha256_file(lora_path),
                     "meta": lmeta}
        print(f"[wm] loaded existing LoRA adapter {lora_path}", flush=True)

    templates = [x.strip().upper() for x in args.templates.split(",") if x.strip()]
    policies = [x.strip() for x in args.policies.split(",") if x.strip()]
    for tm in templates:
        if tm not in TEMPLATES:
            raise ValueError(f"unknown template {tm}")
    allowed = {"truncated_ctx256", "no_note", "decoy", "recent", "salient", "bm25",
               "bm25_scratchpad", "bm25_scratchpad_copy"}
    for p in policies:
        if p not in allowed:
            raise ValueError(f"unknown policy {p}")

    rows = []
    enc_fn = lambda s: tok.encode(s, add_special_tokens=False).ids
    dec_fn = lambda ids: tok.decode([int(x) for x in ids])
    for i, t in enumerate(tasks):
        # Build active buffer + decoy archive once per task.
        buf = WorkingMemoryBuffer(enc_fn, dec_fn,
                                  budget_tokens=int(args.budget), max_notes=int(args.max_notes))
        buf.observe(t["context"])
        decoy_text = decoy_context_for(t, book_ids_cache, books, tok)
        dbuf = WorkingMemoryBuffer(enc_fn, dec_fn,
                                   budget_tokens=int(args.budget), max_notes=int(args.max_notes))
        dbuf.observe(decoy_text)
        decoy_archive = list(dbuf.archive)
        gold_norms = [clean_norm(g) for g in t["gold_facts"]]

        per_policy_note = {}
        per_policy_det = {}
        for p in policies:
            if p == "truncated_ctx256":
                per_policy_note[p] = t["context"]
            elif p == "no_note":
                per_policy_note[p] = ""
            elif p == "decoy":
                det = buf.retrieve_details(t["query"], policy="decoy",
                                           decoy_archive=decoy_archive)
                per_policy_det[p] = det
                per_policy_note[p] = det["note"]
            elif p in ("bm25_scratchpad", "bm25_scratchpad_copy"):
                det = buf.retrieve_details(t["query"], policy="bm25")
                per_policy_det[p] = det
                per_policy_note[p] = det["note"]
            else:
                det = buf.retrieve_details(t["query"], policy=p)
                per_policy_det[p] = det
                per_policy_note[p] = det["note"]

        for tm in templates:
            q = t["query_prefix"] if tm in ("D", "E") else t["query"]
            for p in policies:
                note = per_policy_note[p]
                qp = q
                aligned_changed = False
                copy_idx = None
                copy_used = False
                if p in ("bm25_scratchpad", "bm25_scratchpad_copy"):
                    if p == "bm25_scratchpad_copy":
                        copy_idx, qp, ainfo = evidence_copy_index(q, note, t["candidates"])
                    else:
                        qp, ainfo = evidence_aligned_query(q, note)
                    aligned_changed = bool(ainfo.get("changed", False))
                    copy_used = copy_idx is not None
                prompt = make_memory_prompt(note, qp, tm)
                # Safety: active-buffer prompts should fit the 256-token cortex;
                # if not, trim the note token-wise while preserving the suffix.
                ids_check = tok.encode(prompt, add_special_tokens=False).ids
                if p != "truncated_ctx256" and len(ids_check) > model.ctx:
                    room = max(0, len(ids_check) - model.ctx)
                    note_ids = tok.encode(note, add_special_tokens=False).ids
                    note = tok.decode([int(x) for x in note_ids[:max(0, len(note_ids) - room)]])
                    prompt = make_memory_prompt(note, qp, tm)
                correct, nll, plen = score_prompt(
                    model, tok, prompt, t["candidate_ids"], t["answer"], dev,
                    copy_idx=copy_idx, copy_bonus=(8.0 if copy_idx is not None else 0.0))
                note_norm = clean_norm(note)
                gold_in_note = all(g and g in note_norm for g in gold_norms)
                rows.append({
                    "id": t["id"], "book": t["book"], "kind": t["kind"],
                    "template": tm, "policy": p,
                    "correct": int(correct), "nll": round(float(nll), 5),
                    "prompt_tokens": int(plen),
                    "note_tokens": int(len(tok.encode(note, add_special_tokens=False).ids)) if note else 0,
                    "gold_in_note": bool(gold_in_note),
                    "aligned_changed": bool(aligned_changed),
                    "copy_used": bool(copy_used),
                    "used_note": bool(note) and p not in ("truncated_ctx256", "no_note"),
                })
        if (i + 1) % 10 == 0 or i + 1 == len(tasks):
            print(f"[wm] scored {i+1}/{len(tasks)} tasks elapsed={time.time()-t0:.1f}s", flush=True)

    # Aggregate
    agg = {}
    for tm in templates:
        agg[tm] = {}
        for p in policies:
            rs = [r for r in rows if r["template"] == tm and r["policy"] == p]
            agg[tm][p] = summarize(rs)

    # Retrieval diagnostics (note contains gold fact) for buffer policies
    retrieval_hit = {}
    for tm in templates:
        retrieval_hit[tm] = {}
        for p in policies:
            if p in ("truncated_ctx256", "no_note"):
                continue
            rs = [r for r in rows if r["template"] == tm and r["policy"] == p]
            retrieval_hit[tm][p] = round(
                sum(int(r["gold_in_note"]) for r in rs) / max(len(rs), 1), 4)

    kv = None
    if not args.no_kv:
        kv_prompt = tok.decode([int(x) for x in book_ids_cache[books[0]][:110]])
        kv = kv_cache_check(model, tok, dev, prompt_text=kv_prompt, n_new=24)
    if kv is not None:
        print("[wm] kv", json.dumps(kv), flush=True)

    elapsed = round(time.time() - t0, 2)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    titles = {int(b["id"]): b.get("title", "") for b in meta.get("books", [])}
    result = {
        "schema": "working_memory_eval_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": elapsed,
        "device": str(dev),
        "model": {"checkpoint": str(CKPT.relative_to(ROOT)),
                  "checkpoint_sha256": sha256_file(CKPT),
                  "params": int(sum(p.numel() for p in model.parameters())),
                  "ctx": int(model.ctx), "tokenizer": "corpus_v2/bpe_16k.json",
                  "lora": lora_info},
        "books": [{"id": int(b), "title": titles.get(int(b), "")} for b in books],
        "n_tasks": len(tasks),
        "tasks_by_kind": {k: sum(1 for t in tasks if t["kind"] == k)
                          for k in sorted({t["kind"] for t in tasks})},
        "facts_outside_ctx256": n_invisible,
        "budget_tokens": int(args.budget),
        "max_notes": int(args.max_notes),
        "templates": templates,
        "policies": policies,
        "results": agg,
        "retrieval_gold_in_note_rate": retrieval_hit,
        "kv_cache_check": kv,
        "tasks_sha256": sha256_file(args.tasks_out) if Path(args.tasks_out).exists() else None,
        "code_sha256": {
            "working_memory.py": sha256_file(ROOT / "working_memory.py"),
            "working_memory_eval.py": sha256_file(ROOT / "working_memory_eval.py"),
        },
        "notes": [
            "Synthetic planted-fact long-context benchmark; books are disjoint from the 10x root and x10 eval splits.",
            "truncated_ctx256 sees only the last 256 prompt tokens; planted facts are verified outside that window.",
            "decoy uses the same BM25 buffer over an unrelated heldout book window.",
            "No model weights are trained or changed; this tests parameter-free buffer + existing cortex.",
        ],
    }
    out = Path(args.out)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[wm] wrote {out} elapsed={elapsed}s", flush=True)
    # compact summary for terminal
    for tm in templates:
        print(f"[wm] template {tm}:")
        for p in policies:
            m = agg[tm][p]
            hit = retrieval_hit[tm].get(p)
            print(f"  {p:16s} n={m['n']:3d} top1={m['top1']:.4f} nll={m['nll']:.4f} "
                  f"note_tok={m['avg_note_tokens']:.1f} prompt_tok={m['avg_prompt_tokens']:.1f}"
                  + (f" gold_in_note={hit:.3f}" if hit is not None else ""))


if __name__ == "__main__":
    main()
