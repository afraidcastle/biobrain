"""Build a 10x-scale (40-book) episodic memory root in resumable chunks.

Usage:
  python3.13 scale_memory_x10.py --read 0 10
  python3.13 scale_memory_x10.py --read 10 20
  python3.13 scale_memory_x10.py --read 20 30
  python3.13 scale_memory_x10.py --read 30 40
  python3.13 scale_memory_x10.py --finalize

Each read chunk encodes 10 books x 7,968 tokens (79,670 tokens) through the
current 16k GELU + sleep LoRA cortex, staying well under the 3-minute GPU cap.
Outputs:
  cortex_v2/episodic_memory_16k_x10_raw.pt        (~318k episodes)
  cortex_v2/episodic_memory_16k_x10_compressed.pt (~159k episodes, surprise-50)
  cortex_v2/memory_gate_16k_x10_compressed.json
  memory_x10_results.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))

from cortex_v2 import OwnCortex, OwnBrain
from compress_memory import prune_by_surprise, calibrate_gate_for, eval_on_cloze
from tasks_v1 import load_tasks
from corpus_v2 import clean_book

CFG = ROOT / "configs/memory_x10_books.json"
RAW = ROOT / "cortex_v2/episodic_memory_16k_x10_raw.pt"
COMP = ROOT / "cortex_v2/episodic_memory_16k_x10_compressed.pt"
GATE = ROOT / "cortex_v2/memory_gate_16k_x10_compressed.json"
RES = ROOT / "memory_x10_results.json"
TOK_PATH = ROOT / "corpus_v2/bpe_16k.json"
MAX_ITEMS = 500_000
TOKENS_PER_BOOK = 7968
MAX_TOKENS = 500_000


def load_books():
    return json.loads(CFG.read_text(encoding="utf-8"))["books"]


def tokens_for_book(b, tok):
    bid = str(b["id"])
    if b["token_source"] == "stream_bin":
        p = ROOT / "corpus_v2/v2_16k/stream" / f"pg{bid}.bin"
        arr = np.memmap(p, dtype=np.uint16, mode="r")
        return [int(x) for x in np.array(arr[:min(TOKENS_PER_BOOK, len(arr))])]
    cache = ROOT / "corpus_v2/memory_x10_tokens" / f"pg{bid}.npy"
    if cache.exists():
        ids = np.load(cache)
        return [int(x) for x in ids[:TOKENS_PER_BOOK]]
    cache.parent.mkdir(parents=True, exist_ok=True)
    raw = (ROOT / "data/gutenberg_raw" / f"pg{bid}.txt").read_text(encoding="utf-8", errors="ignore")
    text, _title, _marked = clean_book(raw)
    ids = tok.encode(text, add_special_tokens=False).ids[:TOKENS_PER_BOOK + 64]
    ids = ids[:TOKENS_PER_BOOK]
    np.asarray(ids, dtype=np.uint16).tofile(cache)
    return ids


def do_read(start, end):
    t0 = time.time()
    books = load_books()
    cortex = OwnCortex(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt")
    tok = Tokenizer.from_file(str(TOK_PATH))
    print(f"[x10] read [{start},{end}) | cortex {cortex.name} lora={cortex.lora_loaded} "
          f"| existing raw={RAW.exists()}", flush=True)
    if RAW.exists():
        brain = OwnBrain(cortex, memory_path=RAW, gate_threshold=None, max_items=MAX_ITEMS)
    else:
        brain = OwnBrain(cortex, memory_path=None, gate_threshold=None, max_items=MAX_ITEMS)
    print(f"[x10] starting episodes={len(brain.memory)} docs={len(brain.docs)}", flush=True)
    for i in range(start, min(end, len(books))):
        b = books[i]
        t1 = time.time()
        ids = tokens_for_book(b, tok)
        if len(ids) < 100:
            print(f"[x10] skip {b['id']} too short ({len(ids)} ids)", flush=True)
            continue
        prov = {
            "source": "corpus_v2", "id": str(b["id"]), "title": b["title"],
            "url": b.get("url", f"https://www.gutenberg.org/ebooks/{b['id']}"),
            "license": "public domain (Project Gutenberg)",
            "split": "x10_memory_root",
            "text": cortex.decode(ids)[:8000],
            "cortex_lora": bool(cortex.lora_loaded),
        }
        st = brain.read_tokens(ids, provenance=prov, doc_id=int(b["index"]))
        print(f"[x10] {i:02d} pg{b['id']} {b['title'][:40]:40s} n={st['n']} "
              f"base_nll={st['base_nll']:.3f} top1={st['base_top1']*100:.1f}% "
              f"eps={len(brain.memory)} ({time.time()-t1:.1f}s)", flush=True)
    brain.save(RAW)
    print(f"[x10] chunk [{start},{end}) done: eps={len(brain.memory)} docs={len(brain.docs)} "
          f"raw={RAW.stat().st_size/1e6:.2f}MB elapsed={time.time()-t0:.1f}s", flush=True)


def do_finalize():
    t0 = time.time()
    books = load_books()
    assert RAW.exists(), "raw x10 store missing; run read chunks first"
    cortex = OwnCortex(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt")
    brain = OwnBrain(cortex, memory_path=RAW, gate_threshold=None, max_items=MAX_ITEMS)
    print(f"[x10] loaded raw eps={len(brain.memory)} docs={len(brain.docs)}", flush=True)
    per_doc = {}
    dids = brain.memory.doc_ids.detach().cpu().numpy()
    for d in np.unique(dids):
        per_doc[str(int(d))] = int((dids == d).sum())

    t1 = time.time()
    pruned = prune_by_surprise(brain.memory, 0.5, max_items=MAX_ITEMS)
    meta = dict(brain.memory.meta)
    meta["pruning"] = "surprise_top50_per_doc"
    meta["x10_books"] = [{"index": b["index"], "id": str(b["id"]), "title": b["title"]} for b in books]
    pruned.meta = meta
    pruned.save(COMP, meta=meta)
    print(f"[x10] pruned {len(brain.memory)} -> {len(pruned)} eps "
          f"({COMP.stat().st_size/1e6:.2f}MB) in {time.time()-t1:.1f}s", flush=True)

    t2 = time.time()
    gate = calibrate_gate_for(pruned, cortex, target_tpr=0.85, n_prompts=200)
    gate_out = {
        "tag": "16k_x10", "store": "x10_surprise_50", "threshold": gate["threshold"],
        "method": gate.get("method"), "mem_use_rate": gate.get("mem_use_rate"),
        "val_use_rate": gate.get("val_use_rate"), "stream_median": gate.get("stream_median"),
        "val_median": gate.get("val_median"), "episodes": len(pruned),
        "bytes": COMP.stat().st_size, "MB": round(COMP.stat().st_size / 1e6, 3),
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cortex": {"checkpoint": str(ROOT / "runs/abl_16k_fullkv_gelu_full/best.pt"),
                   "lora_loaded": bool(cortex.lora_loaded),
                   "lora_path": cortex.lora_path if cortex.lora_loaded else None},
    }
    GATE.write_text(json.dumps(gate_out, indent=1), encoding="utf-8")
    print(f"[x10] gate threshold {gate['threshold']} use={gate.get('mem_use_rate')} "
          f"val={gate.get('val_use_rate')} ({time.time()-t2:.1f}s)", flush=True)

    t3 = time.time()
    tasks = [t for t in load_tasks() if t["kind"] == "cloze_mc"]
    ev = eval_on_cloze(cortex, pruned, tasks, None, gate["threshold"])
    print(f"[x10] cloze base/gated: gated={ev['gated']['acc']:.4f} "
          f"(mem {ev['gated']['acc_mem_books']:.4f}, unseen {ev['gated']['acc_unseen']:.4f}, "
          f"used {ev['gated']['used']}) ({time.time()-t3:.1f}s)", flush=True)

    results = {
        "protocol": {
            "name": "memory_x10_scale_v1",
            "books": len(books),
            "tokens_per_book": TOKENS_PER_BOOK,
            "cortex": "runs/abl_16k_fullkv_gelu_full/best.pt + sleep_lora",
            "gate_threshold": gate["threshold"],
            "verified_by": "scale_memory_x10.py --finalize",
        },
        "books": books,
        "raw": {"path": str(RAW), "episodes": len(brain.memory),
                "per_doc": per_doc, "MB": round(RAW.stat().st_size / 1e6, 3)},
        "compressed": {"path": str(COMP), "episodes": len(pruned),
                       "MB": round(COMP.stat().st_size / 1e6, 3)},
        "gate": gate_out,
        "cloze_mc": {"gated": round(ev["gated"]["acc"], 4),
                     "gated_mem_books": round(ev["gated"]["acc_mem_books"], 4),
                     "gated_unseen": round(ev["gated"]["acc_unseen"], 4),
                     "gated_used": ev["gated"]["used"],
                     "ungated": round(ev["ungated"]["acc"], 4)},
        "seconds_finalize": round(time.time() - t0, 1),
    }
    RES.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[x10] wrote {RES} in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", nargs=2, type=int, metavar=("START", "END"))
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args()
    if args.read:
        do_read(args.read[0], args.read[1])
    elif args.finalize:
        do_finalize()
    else:
        ap.error("pass --read START END or --finalize")


if __name__ == "__main__":
    main()
