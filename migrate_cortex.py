"""migrate_cortex.py — rebuild the brain layer for an own BPE cortex checkpoint.

The GPT-2 arm's artefacts are tokenizer-specific (GPT-2 BPE, d=768, word-500
bridge, calibration features).  This script builds the equivalent artefacts for
a checkpoint trained by train_cortex.py on corpus_v2:

  1. EPISODIC STORE  cortex_v2/episodic_memory_{tag}.pt
       SDR (k=64) EpisodicMemory over the own cortex's hidden states (d_model),
       filled by reading held-out stream books from corpus_v2, with per-episode
       doc provenance (id/title/source/url/license/text). Evaluated: streaming
       base vs +episodic top-1/NLL on a held-out continuation + sharp recall.
  2. SEMANTIC BRIDGE cortex_v2/semantic_store_{tag}.pt
       TokenBridgeStore: top-16 next-token transitions per BPE token built from
       corpus_v2 train tokens (the BPE successor of MemoryBridge/SemanticStore),
       with a held-out top-1 check.
  3. CONFIDENCE     cortex_v2/confidence_model_{tag}.json
       ConfidenceMonitor (7 features: base/mix entropy+margin, memory agree,
       max_sim, sim_margin) fit on held-out streaming positions and evaluated
       cross-book: ECE, Brier, AUROC, abstention curve.
  4. cortex_v2/migration_meta.json + a runtime self-test (recall / generate /
       ask with provenance) printed and saved.

Usage
    python3.13 migrate_cortex.py --checkpoint runs/rental_8k/best.pt --tag 8k
    python3.13 migrate_cortex.py --checkpoint runs/tiny_local_4k/best.pt --tag 4k
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from cortex_v2 import C2, OwnBrain, OwnCortex, TokenBridgeStore
from confidence import (ConfidenceMonitor, abstention_curve, auroc, brier, ece)

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def eval_stream(brain, test_ids, alpha=0.2, k=16, temp=0.08):
    c = brain.cortex
    block = min(256, c.max_ctx)
    base_ok = epi_ok = n = 0
    base_nll = epi_nll = 0.0
    for i in range(0, max(len(test_ids) - 1, 0), block):
        blk = [int(x) for x in test_ids[i:i + block]]
        if len(blk) < 2:
            break
        h, logits = c.hidden_logits(blk[:-1])
        tgt = torch.tensor(blk[1:], dtype=torch.long, device=c.device)
        p_b = torch.softmax(logits, dim=-1)
        lp_b = p_b.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12).log()
        mp, _ = brain.memory.query_probs(h, c.V, k=k, temp=temp, exact_thresh=2.0)
        p_m = (1.0 - alpha) * p_b + alpha * mp
        lp_m = p_m.gather(1, tgt[:, None]).squeeze(1).clamp_min(1e-12).log()
        base_nll += float(-lp_b.sum()); epi_nll += float(-lp_m.sum())
        base_ok += int((p_b.argmax(-1) == tgt).sum())
        epi_ok += int((p_m.argmax(-1) == tgt).sum())
        n += int(tgt.numel())
    n = max(n, 1)
    return {"n": n, "base_top1": base_ok / n, "base_nll": base_nll / n,
            "episodic_top1": epi_ok / n, "episodic_nll": epi_nll / n,
            "episodic_gain_pt": (epi_ok - base_ok) / n * 100,
            "nll_delta": (epi_nll - base_nll) / n}


@torch.inference_mode()
def eval_recall(brain, read_ids):
    c = brain.cortex
    block = min(256, c.max_ctx)
    ok = n = 0
    for i in range(0, min(len(read_ids) - 1, 4 * block), block):
        blk = [int(x) for x in read_ids[i:i + block]]
        if len(blk) < 2:
            break
        h, logits = c.hidden_logits(blk[:-1])
        tgt = torch.tensor(blk[1:], dtype=torch.long, device=c.device)
        p_b = torch.softmax(logits, dim=-1)
        mp, _ = brain.memory.query_probs(h, c.V, k=1, temp=0.01, exact_thresh=2.0)
        p_m = 0.2 * p_b + 0.8 * mp
        ok += int((p_m.argmax(-1) == tgt).sum())
        n += int(tgt.numel())
    return ok / max(n, 1)


@torch.inference_mode()
def calibrate_memory_gate(brain, stream_files, out_dir, tag, target_tpr=0.85,
                          n_prompts=300, max_tokens=64, seed_pos=11, seed_neg=13):
    """Calibrate the episodic-memory read gate on sentence-prefix prompts.

    Positives: cloze-style sentence prefixes from stream books in the store.
    Negatives: the same from corpus_v2/val.txt (different books).
    Feature: brain.memory_gate_value(h) = mean nearest-neighbour sim over <=64
    hidden states. Threshold is the (1-target_tpr) percentile of in-store prompt
    scores (recall-oriented read gate); saved to cortex_v2/memory_gate_{tag}.json.
    """
    import re
    word_re = re.compile(r"[A-Za-z][A-Za-z'-]*")

    def prefixes(text, rng, n=n_prompts):
        sents = [re.sub(r"\s+", " ", s).strip()
                 for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))]
        sents = [s for s in sents if 6 <= len(word_re.findall(s)) <= 32]
        out = []
        for _ in range(n):
            if not sents:
                break
            s = rng.choice(sents)
            ms = [m for m in word_re.finditer(s) if m.start() > 8]
            if ms:
                out.append(s[:rng.choice(ms).start()])
        return out

    n_books = max(1, len(brain.docs))
    mem_txts = []
    for sf in stream_files[:n_books]:
        p = C2 / "stream" / (sf.stem + ".txt")
        if p.exists():
            mem_txts.append(p.read_text(encoding="utf-8", errors="ignore")[:30000])
    mem_text = "\n".join(mem_txts)
    val_text = (C2 / "val.txt").read_text(encoding="utf-8", errors="ignore")[:400000]

    def score_many(texts):
        out = []
        for t in texts:
            ids = brain.cortex.encode(t)[:max_tokens]
            if len(ids) < 2:
                continue
            h, _ = brain.cortex.hidden_logits(ids)
            out.append(brain.memory_gate_value(h, max_positions=64))
        return sorted(out)

    pos = score_many(prefixes(mem_text, random.Random(seed_pos)))
    neg = score_many(prefixes(val_text, random.Random(seed_neg)))
    if not pos:
        best = {"threshold": 0.65, "target_tpr": float(target_tpr), "method": "fallback"}
    else:
        idx = max(0, min(len(pos) - 1, int(round((1.0 - float(target_tpr)) * (len(pos) - 1)))))
        thr = round(float(pos[idx]), 4)
        best = {
            "threshold": thr, "target_tpr": float(target_tpr),
            "mem_use_rate": round(sum(x >= thr for x in pos) / len(pos), 3),
            "val_use_rate": round(sum(x >= thr for x in neg) / max(len(neg), 1), 3),
            "stream_median": round(float(pos[len(pos) // 2]), 4),
            "val_median": round(float(neg[len(neg) // 2]), 4) if neg else None,
            "method": f"sentence_prefix_tpr{target_tpr:.2f}",
        }
    out = {
        "tag": tag, "threshold": best["threshold"], "calibration": best,
        "stream_median": best.get("stream_median"), "val_median": best.get("val_median"),
        "feature": "mean nearest-neighbour sim over <=64 hidden states (sentence-prefix prompts)",
        "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    gate_path = out_dir / f"memory_gate_{tag}.json"
    gate_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[memory gate] threshold {out['threshold']} (method {best.get('method')}, "
          f"stream med {out['stream_median']}, val med {out['val_median']}) -> {gate_path.name}",
          flush=True)
    return out, gate_path


@torch.inference_mode()
def collect_calibration(brain, slices, max_positions=4000, alpha=0.2):
    """slices: list of token id lists (held-out continuations). Returns feats, correct."""
    c = brain.cortex
    block = min(256, c.max_ctx)
    feats, correct = [], []
    for ids in slices:
        for i in range(0, max(len(ids) - 1, 0), block):
            if sum(f.shape[0] for f in feats) >= max_positions:
                break
            blk = [int(x) for x in ids[i:i + block]]
            if len(blk) < 2:
                break
            h, logits = c.hidden_logits(blk[:-1])
            tgt = torch.tensor(blk[1:], dtype=torch.long, device=c.device)
            p_b = torch.softmax(logits, dim=-1)
            mp, _, stats = brain.memory.query_probs(h, c.V, k=brain.k, temp=brain.temp,
                                                    exact_thresh=2.0, return_maxsim=True)
            p_mix = (1.0 - alpha) * p_b + alpha * mp
            f = ConfidenceMonitor.features(p_b, mp, stats["max_sim"], stats["sim_margin"],
                                           alpha=alpha).cpu()
            corr = (p_mix.argmax(-1) == tgt).float().cpu()
            feats.append(f); correct.append(corr)
    if not feats:
        return torch.zeros(0, 7), torch.zeros(0)
    return torch.cat(feats, 0), torch.cat(correct, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--tag", type=str, default=None, help="4k | 8k (default: infer from vocab)")
    ap.add_argument("--tokenizer", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default="cortex_v2")
    ap.add_argument("--stream-books", type=int, default=4)
    ap.add_argument("--stream-tokens", type=int, default=8000)
    ap.add_argument("--test-tokens", type=int, default=1024)
    ap.add_argument("--semantic-tokens", type=int, default=2_000_000)
    ap.add_argument("--calib-books", type=int, default=3)
    ap.add_argument("--calib-tokens", type=int, default=1024)
    ap.add_argument("--calib-positions", type=int, default=4000)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    cortex = OwnCortex(args.checkpoint, tokenizer_path=args.tokenizer, device=args.device)
    tag = args.tag or ("4k" if cortex.V == 4096 else "8k" if cortex.V == 8192 else f"v{cortex.V}")
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = C2 / f"v2_{tag}"
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    books_meta = {str(b["id"]): b for b in json.loads((C2 / "meta.json").read_text(encoding="utf-8"))["books"]}
    stream_files = sorted((data_dir / "stream").glob("*.bin"))
    if not stream_files:
        raise SystemExit(f"no stream bins in {data_dir}")
    print(f"[migrate] {cortex.name} | ckpt {args.checkpoint} | vocab {cortex.V} "
          f"d_model {cortex.d} ctx {cortex.ctx} | tokenizer {cortex.tok_path.name} | tag {tag}",
          flush=True)

    # ---------------- 1. episodic store (SDR + provenance) -------------------
    t1 = time.time()
    brain = OwnBrain(cortex, memory_path=None, max_items=50000)
    eval_books = []
    read_ids_by_book = {}
    for bi, sf in enumerate(stream_files[:args.stream_books]):
        bid = sf.stem.replace("pg", "")
        arr = np.memmap(sf, dtype=np.uint16, mode="r")
        read_ids = arr[:min(args.stream_tokens, max(0, len(arr) - 10))].astype(np.int64).tolist()
        test_ids = arr[len(read_ids):len(read_ids) + args.test_tokens].astype(np.int64).tolist()
        title = books_meta.get(bid, {}).get("title", sf.stem)
        prov = {"source": "corpus_v2", "id": bid, "title": title,
                "url": f"https://www.gutenberg.org/ebooks/{bid}",
                "license": "public domain (Project Gutenberg)",
                "text": cortex.decode(read_ids)[:8000]}
        st = brain.read_tokens(read_ids, provenance=prov, doc_id=bi)
        read_ids_by_book[bi] = read_ids
        eval_books.append({"book": sf.stem, "doc_id": st["doc_id"], "tokens_read": st["n"],
                           "base_top1": st["base_top1"], "base_nll": st["base_nll"],
                           "test_ids": test_ids})
        print(f"[episodic] read {sf.stem} ({st['n']} tokens -> episodes {brain.episodes})", flush=True)
    # streaming evaluation on first book's held-out continuation
    stream_eval = eval_stream(brain, eval_books[0]["test_ids"])
    recall_top1 = eval_recall(brain, read_ids_by_book[0])
    stream_eval["recall_top1"] = recall_top1
    print(f"[episodic eval] {eval_books[0]['book']}: base {stream_eval['base_top1']*100:.2f}% / "
          f"{stream_eval['base_nll']:.4f} -> episodic {stream_eval['episodic_top1']*100:.2f}% / "
          f"{stream_eval['episodic_nll']:.4f} (gain {stream_eval['episodic_gain_pt']:+.2f} pt, "
          f"dNLL {stream_eval['nll_delta']:+.4f}) | recall {recall_top1*100:.1f}%", flush=True)
    mem_path = out_dir / f"episodic_memory_{tag}.pt"
    brain.save(mem_path)
    brain.memory_path = mem_path
    print(f"[episodic] saved {mem_path.name} ({mem_path.stat().st_size/1e6:.2f} MB, "
          f"{brain.episodes} episodes, {len(brain.docs)} docs) in {time.time()-t1:.1f}s", flush=True)
    # calibrate the memory-read gate on independent short stream vs val fragments
    gate, gate_path = calibrate_memory_gate(brain, stream_files, out_dir, tag)
    brain.gate_threshold = float(gate["threshold"])

    # ---------------- 2. token-level semantic bridge -------------------------
    t2 = time.time()
    train = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    store = TokenBridgeStore.build(train, cortex.V, k=16, max_tokens=args.semantic_tokens)
    val = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    n_eval = min(20000, len(val) - 2)
    prev = val[:n_eval].astype(np.int64)
    nxt = val[1:n_eval + 1].astype(np.int64)
    preds = store.predict_top1(prev)
    sem_top1 = float((preds == nxt).mean())
    sem_path = out_dir / f"semantic_store_{tag}.pt"
    store.meta.update({"val_top1_20k": sem_top1})
    store.save(sem_path)
    print(f"[semantic bridge] saved {sem_path.name} ({sem_path.stat().st_size/1e6:.2f} MB, "
          f"V={store.V}, k={store.k}, fit {store.meta['fit_tokens']/1e6:.1f}M tokens) | "
          f"val top-1 {sem_top1*100:.2f}% ({time.time()-t2:.1f}s)", flush=True)

    # ---------------- 3. confidence calibration ------------------------------
    t3 = time.time()
    slices = [b["test_ids"] for b in eval_books[:min(args.calib_books, len(eval_books))]]
    # longer calibration slices: next chunk after test slice of each book
    for bi, sf in enumerate(stream_files[:min(args.calib_books, len(stream_files))]):
        arr = np.memmap(sf, dtype=np.uint16, mode="r")
        start = args.stream_tokens + args.test_tokens
        sl = arr[start:start + args.calib_tokens].astype(np.int64).tolist()
        if sl:
            slices.append(sl)
    feats, correct = collect_calibration(brain, slices, max_positions=args.calib_positions)
    n_pos = int(feats.shape[0])
    calib = {"positions": n_pos}
    if n_pos >= 80:
        rng = np.random.default_rng(42)
        perm = rng.permutation(n_pos)
        n_tr = int(0.6 * n_pos)
        tr, te = perm[:n_tr], perm[n_tr:]
        monitor = ConfidenceMonitor.fit(feats[tr], correct[tr], l2=1e-2, steps=500, lr=0.2,
                                        threshold=0.5)
        conf = monitor.predict(feats[te]).numpy()
        corr_te = correct[te].numpy().astype(float)
        ece_val, ece_rows = ece(conf, corr_te)
        metrics = {
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "accuracy": round(float(corr_te.mean()), 4),
            "ece": round(float(ece_val), 4),
            "ece_bins": ece_rows,
            "brier": round(float(brier(conf, corr_te)), 4),
            "auroc": round(float(auroc(conf, corr_te)), 4),
            "abstention": abstention_curve(conf, corr_te),
        }
        conf_path = out_dir / f"confidence_model_{tag}.json"
        monitor.save(conf_path, extra=metrics)
        calib.update(metrics)
        calib["model_path"] = str(conf_path)
        print(f"[confidence] {n_pos} positions -> ECE {metrics['ece']:.4f} Brier "
              f"{metrics['brier']:.4f} AUROC {metrics['auroc']:.4f} acc {metrics['accuracy']*100:.1f}% "
              f"({time.time()-t3:.1f}s)", flush=True)
    else:
        calib["note"] = "not enough positions for calibration"
        print(f"[confidence] only {n_pos} positions; skipped calibration", flush=True)

    # ---------------- 4. runtime self-test + meta ---------------------------
    reloaded = OwnBrain(cortex, memory_path=mem_path, semantic_path=sem_path,
                        gate_threshold=float(gate["threshold"]))
    cue_ids = read_ids_by_book[0][:6]
    cue = cortex.decode(cue_ids)
    rec_txt, rec_sims = reloaded.recall_text(cue, tokens=16)
    gen_txt = reloaded.generate_text("the ", tokens=24, temperature=0.8, top_k=40)
    ask_res = reloaded.ask("what is this book about?", tokens=24, temperature=0.8)
    self_test = {
        "reload_episodes": reloaded.episodes, "reload_docs": len(reloaded.docs),
        "reload_loaded_from_disk": reloaded.loaded_from_disk,
        "recall_cue": cue, "recall_text": rec_txt[:200],
        "recall_mean_sim": round(float(np.mean(rec_sims)), 4) if rec_sims else None,
        "generate": gen_txt[:200],
        "ask_sources": [(s.get("source"), s.get("title"), s.get("best_sim"))
                        for s in ask_res.get("sources", [])[:2]],
        "ask_answer": ask_res.get("answer", "")[:200],
    }
    print(f"[self-test] reload eps {reloaded.episodes} docs {len(reloaded.docs)} | "
          f"recall {rec_txt[:60]!r} (sim {self_test['recall_mean_sim']}) | "
          f"sources {self_test['ask_sources']}", flush=True)

    migration = {
        "version": 1, "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checkpoint": str(args.checkpoint), "tag": tag,
        "cortex": {"name": cortex.name, "vocab_size": cortex.V, "d_model": cortex.d,
                   "ctx": cortex.ctx, "params": cortex.model.num_params(),
                   "tokenizer": cortex.tok_path.name},
        "artifacts": {
            "episodic_memory": str(mem_path), "episodes": reloaded.episodes,
            "docs": len(reloaded.docs),
            "semantic_store": str(sem_path), "semantic_val_top1_20k": round(sem_top1, 4),
            "confidence_model": str(out_dir / f"confidence_model_{tag}.json") if "model_path" in calib else None,
            "memory_gate": str(gate_path), "gate_threshold": float(gate["threshold"]),
        },
        "episodic_eval": stream_eval,
        "confidence": calib,
        "self_test": self_test,
        "seconds": round(time.time() - t0, 1),
    }
    meta_path = out_dir / f"migration_meta_{tag}.json"
    meta_path.write_text(json.dumps(migration, indent=1), encoding="utf-8")
    print(f"[saved] {meta_path} ({migration['seconds']}s)")


if __name__ == "__main__":
    main()
