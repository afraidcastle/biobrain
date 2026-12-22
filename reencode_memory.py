"""reencode_memory.py — rebuild the compressed episodic store under the current cortex.

After sleep consolidation the cortex weights change; old SDR memory keys were
encoded by the pre-sleep cortex and no longer align. This script re-reads the
same stream books through the (adapter-loaded) cortex, keeps the top surprise
fraction per doc, saves the compressed active store, and recalibrates the read
gate (sentence-prefix TPR 85%).

Outputs (tag=8k):
    cortex_v2/episodic_memory_8k_compressed.pt   (adapter-aligned active store)
    cortex_v2/episodic_memory_8k_sleepraw.pt     (unpruned adapter-aligned raw)
    cortex_v2/memory_gate_8k_compressed.json     (recalibrated gate)
    memory_reencode_results.json
The pre-sleep base store is archived as
    cortex_v2/episodic_memory_8k_compressed_base.pt (+ gate ..._base.json)
if it does not exist yet (never overwrites the archive).

Usage
    python3.13 reencode_memory.py --tag 8k
    python3.13 reencode_memory.py --tag 8k --lora none     # base model store
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from compress_memory import calibrate_gate_for, eval_on_cloze, prune_by_surprise
from cortex_v2 import C2, OwnBrain, OwnCortex
from tasks_v1 import load_tasks

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="8k")
    ap.add_argument("--checkpoint", type=str, default="runs/rental_8k/best.pt")
    ap.add_argument("--lora", type=str, default="auto", help="auto | none | path/to/adapter.pt")
    ap.add_argument("--out-dir", type=str, default="cortex_v2")
    ap.add_argument("--stream-books", type=int, default=4)
    ap.add_argument("--stream-tokens", type=int, default=7968)
    ap.add_argument("--keep-frac", type=float, default=0.25)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    t0 = time.time()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.lora == "none":
        cortex = OwnCortex(args.checkpoint, device=args.device, auto_lora=False)
    elif args.lora == "auto":
        cortex = OwnCortex(args.checkpoint, device=args.device, auto_lora=True)
    else:
        cortex = OwnCortex(args.checkpoint, device=args.device, lora_path=args.lora)
    print(f"[reencode] {cortex.name} | lora_loaded={cortex.lora_loaded} "
          f"({cortex.lora_path if cortex.lora_loaded else 'none'}) | "
          f"V={cortex.V} d={cortex.d} dev={cortex.device}", flush=True)

    data_dir = C2 / f"v2_{args.tag}"
    stream_files = sorted((data_dir / "stream").glob("*.bin"))
    meta_all = json.loads((C2 / "meta.json").read_text(encoding="utf-8"))
    books_meta = {str(b["id"]): b for b in meta_all.get("books", [])}

    # archive the pre-sleep base compressed store once
    active = out_dir / f"episodic_memory_{args.tag}_compressed.pt"
    gate_active = out_dir / f"memory_gate_{args.tag}_compressed.json"
    base_arch = out_dir / f"episodic_memory_{args.tag}_compressed_base.pt"
    gate_base_arch = out_dir / f"memory_gate_{args.tag}_compressed_base.json"
    if active.exists() and not base_arch.exists() and cortex.lora_loaded:
        shutil.copy2(active, base_arch)
        if gate_active.exists():
            shutil.copy2(gate_active, gate_base_arch)
        print(f"[archive] saved base compressed store -> {base_arch.name}", flush=True)

    # re-read stream books through the current cortex
    brain = OwnBrain(cortex, memory_path=None)
    for bi, sf in enumerate(stream_files[:args.stream_books]):
        bid = sf.stem.replace("pg", "")
        arr = np.memmap(sf, dtype=np.uint16, mode="r")
        ids = arr[:min(args.stream_tokens, len(arr))].astype(np.int64).tolist()
        prov = {"source": "corpus_v2", "id": bid,
                "title": books_meta.get(bid, {}).get("title", sf.stem),
                "url": f"https://www.gutenberg.org/ebooks/{bid}",
                "license": "public domain (Project Gutenberg)",
                "text": cortex.decode(ids)[:8000],
                "cortex_lora": bool(cortex.lora_loaded)}
        st = brain.read_tokens(ids, provenance=prov, doc_id=bi)
        print(f"[reencode] read {sf.stem}: {st['n']} tok, base nll {st['base_nll']:.4f} "
              f"top1 {st['base_top1']*100:.1f}% -> eps {brain.episodes}", flush=True)
    raw_path = out_dir / f"episodic_memory_{args.tag}_sleepraw.pt"
    brain.save(raw_path)
    raw_meta = {
        "docs": dict(brain.docs), "next_doc_id": int(brain.next_doc_id),
        "cortex": {"vocab": cortex.V, "d": cortex.d,
                   "checkpoint": cortex.checkpoint_path,
                   "tokenizer": str(cortex.tok_path),
                   "lora_loaded": bool(cortex.lora_loaded),
                   "lora_path": cortex.lora_path if cortex.lora_loaded else None},
        "key_mode": brain.memory.key_mode, "sdr_k": int(brain.memory.sdr_k),
    }

    # surprise-prune and save active compressed store
    pruned = prune_by_surprise(brain.memory, args.keep_frac)
    pruned.meta = raw_meta
    pruned.save(active, meta=raw_meta)
    bytes_out = active.stat().st_size
    print(f"[reencode] kept top {args.keep_frac:.0%} surprise per doc: "
          f"{len(brain.memory)} -> {len(pruned)} episodes | active {active.name} "
          f"{bytes_out/1e6:.3f} MB", flush=True)

    # recalibrate memory gate on sentence-prefix prompts with current cortex/store
    gate = calibrate_gate_for(pruned, cortex)
    gate_out = {
        "tag": args.tag, "store": f"reencoded_surprise_{int(round(args.keep_frac*100))}",
        "threshold": gate["threshold"], "method": gate.get("method"),
        "mem_use_rate": gate.get("mem_use_rate"), "val_use_rate": gate.get("val_use_rate"),
        "stream_median": gate.get("stream_median"), "val_median": gate.get("val_median"),
        "bytes": bytes_out, "MB": round(bytes_out / 1e6, 3),
        "episodes": len(pruned), "lora_loaded": bool(cortex.lora_loaded),
        "lora_path": cortex.lora_path if cortex.lora_loaded else None,
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    gate_active.write_text(json.dumps(gate_out, indent=1), encoding="utf-8")
    print(f"[reencode] gate threshold {gate['threshold']} ({gate.get('method')}) -> "
          f"{gate_active.name}", flush=True)

    # quick cloze evaluation under the current cortex/store/gate
    tasks = [t for t in load_tasks() if t["kind"] == "cloze_mc"]
    ev = eval_on_cloze(cortex, pruned, tasks, None, gate["threshold"])
    base_ok = {True: 0, False: 0}
    n = {True: 0, False: 0}
    from verifier import candidate_scores
    for t in tasks:
        _, bb = candidate_scores(cortex, t["prompt"], t["candidates"], brain=None, normalize=True)
        flag = bool(t["meta"].get("memory_book"))
        base_ok[flag] += int(bb == int(t["answer"]))
        n[flag] += 1
    base_acc = (base_ok[True] + base_ok[False]) / len(tasks)
    res = {
        "protocol": {"name": "memory_reencode_v1", "tag": args.tag,
                     "checkpoint": args.checkpoint, "lora_loaded": bool(cortex.lora_loaded),
                     "lora_path": cortex.lora_path if cortex.lora_loaded else None,
                     "keep_frac": args.keep_frac, "gate_threshold": gate["threshold"],
                     "built": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "store": {"path": str(active), "episodes": len(pruned), "bytes": bytes_out,
                  "MB": round(bytes_out / 1e6, 3)},
        "cloze_mc": {"base": round(base_acc, 4),
                     "base_mem_books": round(base_ok[True] / max(n[True], 1), 4),
                     "base_unseen": round(base_ok[False] / max(n[False], 1), 4),
                     "gated": round(ev["gated"]["acc"], 4),
                     "gated_mem_books": round(ev["gated"]["acc_mem_books"], 4),
                     "gated_unseen": round(ev["gated"]["acc_unseen"], 4),
                     "gated_used": ev["gated"]["used"],
                     "ungated": round(ev["ungated"]["acc"], 4)},
        "seconds": round(time.time() - t0, 1),
    }
    (ROOT / "memory_reencode_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[reencode] cloze_mc base {base_acc*100:.1f}% | gated {ev['gated']['acc']*100:.1f}% "
          f"(mem {ev['gated']['acc_mem_books']*100:.1f}% / unseen {ev['gated']['acc_unseen']*100:.1f}%, "
          f"used {ev['gated']['used']}) | saved memory_reencode_results.json ({res['seconds']}s)",
          flush=True)


if __name__ == "__main__":
    main()
