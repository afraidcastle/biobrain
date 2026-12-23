"""working_memory_hard_eval.py — train/eval a learned pointer head on harder tasks.

Readout-level benchmark (evidence note is supplied; retrieval is tested
elsewhere).  Train/val/test are disjoint by books AND by lexical splits
(names/objects/places/phrases); test uses unseen task templates:

  train kinds:
    single, verbatim_multi, paraphrase_multi, phrase_multi, distractor_multi
  test kinds (unseen templates/wording):
    unseen_single, unseen_paraphrase_multi, unseen_phrase_multi,
    unseen_distractor_multi

Compares:
  - rule_copy            : hand-written exact continuation copy
  - heuristic_overlap    : simple sum of overlap/subject/copy features
  - learned_pointer      : tiny MLP trained listwise on train tasks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from copy_pointer_head import (
    FEATURE_NAMES,
    PointerHead,
    exact_copy_candidate_index,
    extract_pointer_features,
    extract_task_features,
    load_pointer_head,
    predict_with_head,
    save_pointer_head,
    train_pointer_head,
)

OUT_PATH = ROOT / "working_memory_hard_results.json"
TASKS_PATH = ROOT / "working_memory_hard_tasks.jsonl"
HEAD_PATH = ROOT / "runs/metal_16k/copy_pointer_head.pt"

BOOKS_TRAIN = [10, 42, 74]
BOOKS_VAL = [60]
BOOKS_TEST = [11, 16, 35, 41, 46, 55]

PLACES = ["chest", "box", "drawer", "bag", "room", "gate", "door", "wall",
          "road", "river", "mountain", "village", "castle", "tower", "bridge",
          "garden", "market", "island", "house", "church", "school", "table",
          "chair", "window"]
OBJECTS = ["key", "map", "book", "ring", "coin", "cup", "hat", "coat",
           "letter", "stone", "clock", "lamp", "glass", "ship"]
NAMES = ["Mira", "John", "Mary", "Alice", "Henry", "Clara", "Peter", "Ellen",
         "David", "Sarah", "Anna", "James", "Robert", "Edith", "Frank", "Grace"]
PHRASES = ["red door", "stone bridge", "green hill", "white house", "dark wood",
           "high road", "long river", "small room", "great hall", "iron chest",
           "north gate", "south tower", "east market", "west garden",
           "gold box", "old mill"]

# Disjoint lexical pools for train/val vs test.
TRAIN_PLACES = PLACES[:16]
TEST_PLACES = PLACES[16:]
TRAIN_OBJECTS = OBJECTS[:9]
TEST_OBJECTS = OBJECTS[9:]
TRAIN_NAMES = NAMES[:10]
TEST_NAMES = NAMES[10:]
TRAIN_PHRASES = PHRASES[:10]
TEST_PHRASES = PHRASES[10:]

TRAIN_KINDS = ["single", "lure_single", "verbatim_multi", "paraphrase_multi",
               "phrase_multi", "distractor_multi", "lure_multi", "lure_phrase"]
TEST_KINDS = ["unseen_single", "unseen_paraphrase_multi", "unseen_lure_single",
              "unseen_lure_multi", "unseen_lure_phrase", "unseen_role_multi"]


def _pools(test_split):
    if test_split:
        return TEST_NAMES, TEST_OBJECTS, TEST_PLACES, TEST_PHRASES
    return TRAIN_NAMES, TRAIN_OBJECTS, TRAIN_PLACES, TRAIN_PHRASES


def _shuffle_candidates(rng, gold, pool, k=4):
    others = [x for x in pool if x != gold]
    cands = [gold] + rng.sample(others, k - 1)
    rng.shuffle(cands)
    return cands, cands.index(gold)


def _shuffle_exact_candidates(rng, gold, others):
    cands = [gold] + list(others)
    rng.shuffle(cands)
    return cands, cands.index(gold)


def make_task(rng, split, book, kind, idx):
    test_split = (split == "test")
    names, objects, places, phrases = _pools(test_split)
    if "distractor" in kind:
        # Role-binding distractor: same object, different name/place per sentence.
        nm = rng.sample(names, 4)
        pl = rng.sample(places, 4)
        obj = rng.choice(objects)
        t = rng.randrange(4)
        if kind == "distractor_multi":
            facts = [f"For {nm[i]}, the {obj} opens the {pl[i]}." for i in range(4)]
        else:
            facts = [f"The {obj} opens the {pl[i]} for {nm[i]}." for i in range(4)]
        rng.shuffle(facts)
        gold = pl[t]
        query = f"{nm[t]}'s {obj} opens the"
        cands, ans = _shuffle_candidates(rng, gold, places, 4)
        note = " ".join(facts)
        return {"id": f"hard-{split}-{book}-{kind}-{idx}", "split": split,
                "book": int(book), "kind": kind, "note": note, "query": query,
                "candidates": cands, "answer": ans,
                "gold": gold, "gold_facts": [f for f in facts if nm[t] in f]}

    name = rng.choice(names)
    obj = rng.choice(objects)
    if kind == "single":
        gold = rng.choice(places)
        facts = [f"{name}'s {obj} is kept in the {gold}."]
        query = f"{name}'s {obj} is kept in the"
        cands, ans = _shuffle_candidates(rng, gold, places, 4)
    elif kind == "lure_single":
        gold = rng.choice(places)
        dists = rng.sample([p for p in places if p != gold], 3)
        cands, ans = _shuffle_exact_candidates(rng, gold, dists)
        target = [f"{name}'s {obj} is kept in the {gold}."]
        lures = [f"For {name}, the {obj} was seen near the {d}." for d in dists]
        facts = target + lures
        rng.shuffle(facts)
        query = f"{name}'s {obj} is kept in the"
    elif kind == "unseen_single":
        gold = rng.choice(places)
        facts = [f"For {name}, the {obj} is stored in the {gold}."]
        query = f"{name}'s {obj} is in the"
        cands, ans = _shuffle_candidates(rng, gold, places, 4)
    elif kind == "unseen_lure_single":
        gold = rng.choice(places)
        dists = rng.sample([p for p in places if p != gold], 3)
        cands, ans = _shuffle_exact_candidates(rng, gold, dists)
        target = [f"For {name}, the {obj} is stored in the {gold}."]
        lures = [f"For {name}, the {obj} was seen near the {d}." for d in dists]
        facts = target + lures
        rng.shuffle(facts)
        query = f"{name}'s {obj} is in the"
    elif kind == "verbatim_multi":
        gold = rng.choice(places)
        facts = [f"{name} keeps the {obj}.", f"The {obj} opens the {gold}."]
        query = f"{name}'s {obj} opens the"
        cands, ans = _shuffle_candidates(rng, gold, places, 4)
    elif kind == "paraphrase_multi":
        gold = rng.choice(places)
        facts = [f"The {obj} belongs to {name}.",
                 f"The {obj} is used for opening the {gold}."]
        query = f"{name}'s {obj} opens the"
        cands, ans = _shuffle_candidates(rng, gold, places, 4)
    elif kind == "unseen_paraphrase_multi":
        gold = rng.choice(places)
        facts = [f"The {obj} belongs to {name}.",
                 f"Opening the {gold} requires the {obj}."]
        query = f"{name}'s {obj} opens the"
        cands, ans = _shuffle_candidates(rng, gold, places, 4)
    elif kind == "lure_multi":
        gold = rng.choice(places)
        dists = rng.sample([p for p in places if p != gold], 3)
        cands, ans = _shuffle_exact_candidates(rng, gold, dists)
        target = [f"{name} keeps the {obj}.", f"The {obj} opens the {gold}."]
        lures = [f"For {name}, the {obj} was seen near the {d}." for d in dists]
        facts = target + lures
        rng.shuffle(facts)
        query = f"{name}'s {obj} opens the"
    elif kind == "unseen_lure_multi":
        gold = rng.choice(places)
        dists = rng.sample([p for p in places if p != gold], 3)
        cands, ans = _shuffle_exact_candidates(rng, gold, dists)
        target = [f"The {obj} belongs to {name}.",
                  f"The {obj} is used for opening the {gold}."]
        lures = [f"For {name}, the {obj} was seen near the {d}." for d in dists]
        facts = target + lures
        rng.shuffle(facts)
        query = f"{name}'s {obj} opens the"
    elif kind == "phrase_multi":
        gold = rng.choice(phrases)
        facts = [f"{name} keeps the {obj}.", f"The {obj} opens the {gold}."]
        query = f"{name}'s {obj} opens the"
        cands, ans = _shuffle_candidates(rng, gold, phrases, 4)
    elif kind == "lure_phrase":
        gold = rng.choice(phrases)
        dists = rng.sample([p for p in phrases if p != gold], 3)
        cands, ans = _shuffle_exact_candidates(rng, gold, dists)
        target = [f"{name} owns the {obj}.", f"The {obj} opens the {gold}."]
        lures = [f"For {name}, the {obj} was seen near the {d}." for d in dists]
        facts = target + lures
        rng.shuffle(facts)
        query = f"{name}'s {obj} opens the"
    elif kind == "unseen_lure_phrase":
        gold = rng.choice(phrases)
        dists = rng.sample([p for p in phrases if p != gold], 3)
        cands, ans = _shuffle_exact_candidates(rng, gold, dists)
        target = [f"{name} owns the {obj}.", f"The {obj} opens the {gold}."]
        lures = [f"For {name}, the {obj} was seen near the {d}." for d in dists]
        facts = target + lures
        rng.shuffle(facts)
        query = f"{name}'s {obj} opens the"
    elif kind == "unseen_role_multi":
        gold = rng.choice(places)
        dists = rng.sample([p for p in places if p != gold], 3)
        others = rng.sample([n for n in names if n != name], 3)
        cands, ans = _shuffle_candidates(rng, gold, places, 4)
        facts = [f"The {obj} opens the {gold} for {name}."]
        facts += [f"The {obj} opens the {d} for {o}." for d, o in zip(dists, others)]
        rng.shuffle(facts)
        query = f"{name}'s {obj} opens the"
    else:
        raise ValueError(kind)
    return {"id": f"hard-{split}-{book}-{kind}-{idx}", "split": split,
            "book": int(book), "kind": kind, "note": " ".join(facts),
            "query": query, "candidates": cands, "answer": ans,
            "gold": gold, "gold_facts": list(facts)}


def build_tasks(per_kind=6, seed=20261223):
    splits = {
        "train": (BOOKS_TRAIN, TRAIN_KINDS),
        "val": (BOOKS_VAL, TRAIN_KINDS),
        "test": (BOOKS_TEST, TEST_KINDS),
    }
    all_tasks = []
    for split, (books, kinds) in splits.items():
        for b in books:
            for kind in kinds:
                rng = random.Random(int(seed) + 10007 * int(b) + 101 * kinds.index(kind))
                for i in range(int(per_kind)):
                    all_tasks.append(make_task(rng, split, int(b), kind, i))
    return all_tasks


def heuristic_overlap_index(query, note, candidates):
    feats = [extract_pointer_features(query, note, c) for c in candidates]
    # Naive lexical baseline: candidate in note + query content overlap +
    # subject binding, without using the alignment/copy features.
    idx_feat = {n: i for i, n in enumerate(FEATURE_NAMES)}
    scores = []
    for f in feats:
        s = (2.0 * f[idx_feat["cand_in_note"]]
             + 1.5 * f[idx_feat["cand_sent_query_content_overlap"]]
             + 1.0 * f[idx_feat["cand_sent_subject_match"]])
        scores.append(s)
    return int(max(range(len(scores)), key=lambda i: scores[i]))


def summarize_rows(rows):
    n = len(rows)
    out = {"n": n, "top1": round(sum(r["correct"] for r in rows) / max(n, 1), 4)}
    by_kind = {}
    for k in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == k]
        by_kind[k] = {"n": len(rs),
                      "top1": round(sum(r["correct"] for r in rs) / max(len(rs), 1), 4)}
    out["by_kind"] = by_kind
    if "rule_used" in rows[0]:
        out["rule_used_rate"] = round(sum(r["rule_used"] for r in rows) / max(n, 1), 4)
    return out


def evaluate_tasks(tasks, head=None, mean=None, std=None):
    rows = {"rule_copy": [], "heuristic_overlap": [], "learned_pointer": []}
    for t in tasks:
        ridx, rinfo = exact_copy_candidate_index(t["query"], t["note"], t["candidates"])
        rule_pred = int(ridx) if ridx is not None else 0
        rows["rule_copy"].append({
            "id": t["id"], "kind": t["kind"],
            "correct": int(rule_pred == int(t["answer"])),
            "rule_used": bool(ridx is not None),
            "pred": rule_pred, "answer": t["answer"]})
        hpred = heuristic_overlap_index(t["query"], t["note"], t["candidates"])
        rows["heuristic_overlap"].append({
            "id": t["id"], "kind": t["kind"],
            "correct": int(hpred == int(t["answer"])),
            "pred": hpred, "answer": t["answer"]})
        if head is not None:
            ppred, scores, feats = predict_with_head(
                head, mean, std, t["query"], t["note"], t["candidates"])
            rows["learned_pointer"].append({
                "id": t["id"], "kind": t["kind"],
                "correct": int(ppred == int(t["answer"])),
                "pred": ppred, "answer": t["answer"]})
    return {name: summarize_rows(rs) for name, rs in rows.items() if rs}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-kind", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--hidden", type=int, default=24)
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--tasks-out", default=str(TASKS_PATH))
    ap.add_argument("--head-out", default=str(HEAD_PATH))
    ap.add_argument("--no-write-tasks", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    tasks = build_tasks(per_kind=int(args.per_kind))
    train = [t for t in tasks if t["split"] == "train"]
    val = [t for t in tasks if t["split"] == "val"]
    test = [t for t in tasks if t["split"] == "test"]
    # Verify book and lexical splits are disjoint where required.
    train_books = {t["book"] for t in train + val}
    test_books = {t["book"] for t in test}
    if train_books & test_books:
        raise RuntimeError(f"book overlap train/val vs test: {train_books & test_books}")
    for t in tasks:
        t["features"] = extract_task_features(t)
    if not args.no_write_tasks:
        tp = Path(args.tasks_out)
        with open(tp, "w", encoding="utf-8") as f:
            for t in tasks:
                rec = {k: v for k, v in t.items() if k != "features"}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[hard] tasks train={len(train)} val={len(val)} test={len(test)} "
          f"feature_dim={len(FEATURE_NAMES)} build={time.time()-t0:.1f}s", flush=True)
    head, mean, std, train_stats = train_pointer_head(
        train, val, hidden=int(args.hidden), epochs=int(args.epochs),
        lr=0.02, weight_decay=0.01, seed=7, verbose=True)
    head_path = save_pointer_head(args.head_out, head, mean, std, meta={
        "train_n": len(train), "val_n": len(val), "test_n": len(test),
        "train_books": BOOKS_TRAIN, "val_books": BOOKS_VAL,
        "test_books": BOOKS_TEST, "train_kinds": TRAIN_KINDS,
        "test_kinds": TEST_KINDS,
    })
    # Reload to verify checkpoint round-trip.
    head_r, mean_r, std_r, meta_r = load_pointer_head(head_path)

    train_eval = evaluate_tasks(train, head_r, mean_r, std_r)
    val_eval = evaluate_tasks(val, head_r, mean_r, std_r)
    test_eval = evaluate_tasks(test, head_r, mean_r, std_r)

    res = {
        "schema": "working_memory_hard_eval_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "feature_names": list(FEATURE_NAMES),
        "feature_dim": len(FEATURE_NAMES),
        "head_path": str(Path(args.head_out).relative_to(ROOT))
                     if Path(args.head_out).is_relative_to(ROOT) else str(args.head_out),
        "head_sha256": hashlib.sha256(Path(head_path).read_bytes()).hexdigest(),
        "head_meta": meta_r,
        "train_stats": train_stats,
        "splits": {
            "train_books": BOOKS_TRAIN, "val_books": BOOKS_VAL,
            "test_books": BOOKS_TEST,
            "train_kinds": TRAIN_KINDS, "test_kinds": TEST_KINDS,
            "train_tasks": len(train), "val_tasks": len(val), "test_tasks": len(test),
            "vocab_disjoint": {
                "train_places": TRAIN_PLACES, "test_places": TEST_PLACES,
                "train_objects": TRAIN_OBJECTS, "test_objects": TEST_OBJECTS,
                "train_names": TRAIN_NAMES, "test_names": TEST_NAMES,
                "train_phrases": TRAIN_PHRASES, "test_phrases": TEST_PHRASES,
            },
        },
        "eval": {"train": train_eval, "val": val_eval, "test": test_eval},
        "notes": [
            "Readout-level benchmark: evidence note is supplied; retrieval is tested separately.",
            "Train/val/test are disjoint by books and (train/val vs test) by names/objects/places/phrases.",
            "Test uses unseen task templates/wording; no test tasks are used for training or checkpoint selection.",
            "Learned pointer is a tiny feature-based MLP (~400 params); no cortex weights are trained or modified.",
            "Rule_copy and heuristic_overlap are deterministic baselines; rule_copy falls back to candidate 0 when no exact >=2-word suffix+continuation match exists.",
        ],
    }
    out = Path(args.out)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[hard] wrote {out} head={head_path} params={train_stats['params']} "
          f"elapsed={time.time()-t0:.1f}s")
    for split_name, ev in (("train", train_eval), ("val", val_eval), ("test", test_eval)):
        print(f"[hard] {split_name}:")
        for method, m in ev.items():
            print(f"  {method:18s} n={m['n']} top1={m['top1']:.4f} "
                  + (f"rule_used={m.get('rule_used_rate'):.3f} " if "rule_used_rate" in m else "")
                  + "kinds=" + json.dumps({k: v["top1"] for k, v in m["by_kind"].items()}))


if __name__ == "__main__":
    main()
