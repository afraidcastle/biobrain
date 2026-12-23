"""span_pointer_eval.py — train/eval token-level span pointer (open-ended spans).

No candidate list: the pointer predicts a token span in the supplied evidence
note.  Train/test are disjoint by books and lexical pools, and test templates
are unseen.  Test includes multi-token phrases, numbers, negation/contradiction,
lures, irrelevant sentences, and a deeper bridge-chain stress test.

Compares:
  - rule_span_1 : copy 1 token after longest exact >=2-word query suffix match
  - rule_span_2 : copy 2 tokens after the same match
  - learned_span: tiny start/end MLP over per-token alignment features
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

from span_pointer import (
    SPAN_FEATURE_DIM,
    SPAN_FEATURE_NAMES,
    SpanPointer,
    extract_span_features,
    find_answer_span,
    load_span_pointer,
    predict_span,
    rule_aligned_span,
    save_span_pointer,
    train_span_pointer,
)
from working_memory_hard_eval import (
    BOOKS_TEST,
    BOOKS_TRAIN,
    BOOKS_VAL,
    TEST_NAMES,
    TEST_OBJECTS,
    TEST_PHRASES,
    TEST_PLACES,
    TRAIN_NAMES,
    TRAIN_OBJECTS,
    TRAIN_PHRASES,
    TRAIN_PLACES,
)

OUT_PATH = ROOT / "span_pointer_results.json"
TASKS_PATH = ROOT / "span_pointer_tasks.jsonl"
HEAD_PATH = ROOT / "runs/metal_16k/span_pointer.pt"

TRAIN_KINDS = ["single_span", "phrase_span", "number_span",
               "negation_span", "lure_span"]
TEST_KINDS = ["unseen_single_span", "unseen_phrase_span",
              "unseen_number_span", "unseen_negation_span",
              "unseen_lure_span", "unseen_bridge_span"]

IRRELEVANT = [
    "The sky grew pale above the silent water.",
    "The afternoon passed without a sound.",
    "Nothing moved in the still air.",
    "A soft light filled the quiet room.",
]


def _pools(test_split):
    return (TEST_NAMES, TEST_OBJECTS, TEST_PLACES, TEST_PHRASES) if test_split else (
        TRAIN_NAMES, TRAIN_OBJECTS, TRAIN_PLACES, TRAIN_PHRASES)


def _norm(s):
    return " ".join(t.lower() for t in re.findall(r"[A-Za-z0-9]+", str(s or "")))


def make_span_task(rng, split, book, kind, idx):
    test_split = split == "test"
    names, objects, places, phrases = _pools(test_split)
    name = rng.choice(names)
    obj = rng.choice(objects)
    facts = []
    if kind in ("single_span", "unseen_single_span"):
        gold = rng.choice(places)
        if kind == "single_span":
            facts = [f"For {name}, the {obj} is kept in the {gold}."]
            query = f"{name}'s {obj} is in the"
        else:
            facts = [f"For {name}, the {obj} is stored in the {gold}."]
            query = f"{name}'s {obj} is in the"
        dists = rng.sample([p for p in places if p != gold], 2)
        facts += [f"For {name}, the {obj} was seen near the {d}." for d in dists]
    elif kind in ("phrase_span", "unseen_phrase_span"):
        gold = rng.choice(phrases)
        facts = [f"{name} owns the {obj}.", f"The {obj} opens the {gold}."]
        dists = rng.sample([p for p in phrases if p != gold], 2)
        facts += [f"For {name}, the {obj} was seen near the {d}." for d in dists]
        query = f"{name}'s {obj} opens the"
    elif kind in ("number_span", "unseen_number_span"):
        nums = rng.sample(range(10, 99), 3)
        gold_n = str(nums[0])
        if kind == "number_span":
            facts = [f"For {name}, the {obj} costs {gold_n} coins."]
        else:
            facts = [f"For {name}, the {obj} costs {gold_n} coins."]
        facts += [f"For {name}, the {obj} was sold for {str(n)} coins." for n in nums[1:]]
        query = f"{name}'s {obj} costs"
        gold = gold_n
    elif kind in ("negation_span", "unseen_negation_span"):
        gold = rng.choice(places)
        wrong = rng.choice([p for p in places if p != gold])
        if kind == "negation_span":
            facts = [f"For {name}, the {obj} is not kept in the {wrong}.",
                     f"For {name}, the {obj} is kept in the {gold}."]
            query = f"{name}'s {obj} is kept in the"
        else:
            facts = [f"For {name}, the {obj} is not kept in the {wrong}.",
                     f"For {name}, the {obj} can be found in the {gold}."]
            query = f"{name}'s {obj} is in the"
    elif kind in ("lure_span", "unseen_lure_span"):
        gold = rng.choice(places)
        dists = rng.sample([p for p in places if p != gold], 2)
        if kind == "lure_span":
            facts = [f"For {name}, the {obj} opens the {gold}."]
            facts += [f"For {name}, the {obj} was seen near the {d}." for d in dists]
        else:
            facts = [f"The {obj} belonging to {name} opens the {gold}."]
            facts += [f"The {obj} of {name} was left beside the {d}." for d in dists]
        query = f"{name}'s {obj} opens the"
    elif kind == "unseen_bridge_span":
        gold = rng.choice(places)
        obj2 = rng.choice([o for o in objects if o != obj])
        facts = [f"{name} owns the {obj}.", f"The {obj} unlocks the {obj2}.",
                 f"The {obj2} opens the {gold}."]
        # Distractor chains (same relation words, different entities).
        for _ in range(2):
            on = rng.choice([n for n in names if n != name])
            oo = rng.choice([o for o in objects if o != obj])
            oo2 = rng.choice([o for o in objects if o not in (obj, oo)])
            od = rng.choice([p for p in places if p != gold])
            facts += [f"{on} owns the {oo}.", f"The {oo} unlocks the {oo2}.",
                      f"The {oo2} opens the {od}."]
        query = f"{name}'s {obj} opens the"
    else:
        raise ValueError(kind)
    # Irrelevant sentences (noise), shuffled with facts.
    facts = list(facts) + rng.sample(IRRELEVANT, 2)
    rng.shuffle(facts)
    note = " ".join(facts)
    return {
        "id": f"span-{split}-{book}-{kind}-{idx}",
        "split": split, "book": int(book), "kind": kind,
        "note": note, "query": query, "answer": gold,
    }


def build_span_tasks(per_kind=8, seed=20261223):
    splits = {
        "train": (BOOKS_TRAIN, TRAIN_KINDS),
        "val": (BOOKS_VAL, TRAIN_KINDS),
        "test": (BOOKS_TEST, TEST_KINDS),
    }
    tasks = []
    for split, (books, kinds) in splits.items():
        for b in books:
            for kind in kinds:
                rng = random.Random(int(seed) + 20011 * int(b) + 137 * kinds.index(kind))
                for i in range(int(per_kind)):
                    tasks.append(make_span_task(rng, split, int(b), kind, i))
    for t in tasks:
        t["tokens"], t["span_features"] = extract_span_features(t["query"], t["note"])
        t["gold_span"] = find_answer_span(t["tokens"], t["answer"])
        if t["gold_span"] is None:
            raise RuntimeError(f"gold span missing for {t['id']} answer={t['answer']!r}")
    return tasks


def summarize(rows):
    n = len(rows)
    out = {"n": n, "exact_span": round(sum(int(r["correct"]) for r in rows) / max(n, 1), 4)}
    out["by_kind"] = {}
    for k in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == k]
        out["by_kind"][k] = {"n": len(rs),
                             "exact_span": round(sum(int(r["correct"]) for r in rs) / max(len(rs), 1), 4)}
    return out


def evaluate_span_tasks(tasks, head=None, mean=None, std=None):
    rows = {"rule_span_1": [], "rule_span_2": [], "learned_span": []}
    for t in tasks:
        for name, ms in (("rule_span_1", 1), ("rule_span_2", 2)):
            pred = rule_aligned_span(t["query"], t["note"], max_span=ms)
            ptext = pred["text"] if pred else ""
            rows[name].append({"id": t["id"], "kind": t["kind"],
                               "correct": int(_norm(ptext) == _norm(t["answer"])),
                               "pred": ptext, "answer": t["answer"]})
        if head is not None:
            pred = predict_span(head, mean, std, t["query"], t["note"], max_span=4)
            ptext = pred["text"] if pred else ""
            rows["learned_span"].append({"id": t["id"], "kind": t["kind"],
                                         "correct": int(_norm(ptext) == _norm(t["answer"])),
                                         "pred": ptext, "answer": t["answer"]})
    return {k: summarize(v) for k, v in rows.items() if v}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-kind", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--tasks-out", default=str(TASKS_PATH))
    ap.add_argument("--head-out", default=str(HEAD_PATH))
    ap.add_argument("--no-write-tasks", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    tasks = build_span_tasks(per_kind=int(args.per_kind))
    train = [t for t in tasks if t["split"] == "train"]
    val = [t for t in tasks if t["split"] == "val"]
    test = [t for t in tasks if t["split"] == "test"]
    if not args.no_write_tasks:
        with open(args.tasks_out, "w", encoding="utf-8") as f:
            for t in tasks:
                rec = {k: v for k, v in t.items() if k not in ("span_features", "tokens")}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    head, mean, std, stats = train_span_pointer(
        train, val, hidden=int(args.hidden), epochs=int(args.epochs),
        lr=0.02, weight_decay=0.01, seed=7, verbose=True)
    head_path = save_span_pointer(args.head_out, head, mean, std, meta={
        "train_n": len(train), "val_n": len(val), "test_n": len(test),
        "train_kinds": TRAIN_KINDS, "test_kinds": TEST_KINDS,
        "train_books": BOOKS_TRAIN, "val_books": BOOKS_VAL, "test_books": BOOKS_TEST,
    })
    hr, mr, sr, meta_r = load_span_pointer(head_path)
    ev = {
        "train": evaluate_span_tasks(train, hr, mr, sr),
        "val": evaluate_span_tasks(val, hr, mr, sr),
        "test": evaluate_span_tasks(test, hr, mr, sr),
    }
    res = {
        "schema": "span_pointer_eval_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_seconds": round(time.time() - t0, 2),
        "feature_names": list(SPAN_FEATURE_NAMES),
        "feature_dim": SPAN_FEATURE_DIM,
        "head_path": str(Path(args.head_out).relative_to(ROOT))
                     if Path(args.head_out).is_relative_to(ROOT) else str(args.head_out),
        "head_sha256": hashlib.sha256(Path(head_path).read_bytes()).hexdigest(),
        "head_meta": meta_r,
        "train_stats": stats,
        "splits": {
            "train_books": BOOKS_TRAIN, "val_books": BOOKS_VAL,
            "test_books": BOOKS_TEST, "train_kinds": TRAIN_KINDS,
            "test_kinds": TEST_KINDS, "train_tasks": len(train),
            "val_tasks": len(val), "test_tasks": len(test),
            "lexical_pools_disjoint_train_val_vs_test": {
                "names": [TRAIN_NAMES, TEST_NAMES],
                "places": [TRAIN_PLACES, TEST_PLACES],
                "objects": [TRAIN_OBJECTS, TEST_OBJECTS],
                "phrases": [TRAIN_PHRASES, TEST_PHRASES],
            },
        },
        "eval": ev,
        "notes": [
            "Open-ended token-span readout with evidence supplied; not a full generative LM.",
            "Test uses unseen books, disjoint names/objects/places/phrases, and unseen templates.",
            "Includes multi-token phrases, numbers, negation/contradiction, lures, irrelevant sentences, and a deeper bridge-chain stress test.",
            "No cortex weights trained; pointer is a tiny per-token start/end MLP.",
        ],
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[span] wrote {args.out} head={head_path} params={stats['params']} "
          f"elapsed={time.time()-t0:.1f}s")
    for split in ("train", "val", "test"):
        print(f"[span] {split}:")
        for method, m in ev[split].items():
            print(f"  {method:13s} n={m['n']} exact={m['exact_span']:.4f} "
                  f"kinds={json.dumps({k:v['exact_span'] for k,v in m['by_kind'].items()})}")


if __name__ == "__main__":
    main()
