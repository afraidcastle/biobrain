"""benchmark.py — frozen streaming protocol for the two-speed live learner.

A fixed, comparable streaming benchmark over corpus_big.txt (Item A of the
overnight roadmap). No base retraining: it loads `live_base.pt` (pretrained on
books 0..99 only) and streams the usable books 100..124 in corpus order.

Frozen protocol (recorded in the output JSON so two runs are comparable):
    - vocab V=500 top words of the 100 pretrain books; seed fixed to 0
    - per stream book: read the first 90% (capped at PROTO["max_read_tokens"]),
      test next-word top-1 on the held-out last 10% (capped at
      PROTO["test_sents"] sentences) before and after reading
    - verbatim recall (sharp k=1 mode) on the first PROTO["recall_sents"] read
      sentences, before/after: base vs base+episodic
    - one sleep consolidation after the day's reading (unless --no-sleep),
      rehearsing old pretrain val (PROTO["old_val_sents"] sentences) and the
      streamed test sentences; old-knowledge and new-book base deltas reported
      plus accepted/rolled-back

Output: `benchmark_results.json` (additive protocol + per-book records + summary).
This script never writes/overwrites any checkpoint or data file.

Usage:
    python3.13 benchmark.py --books 2            # smoke (must run under the cap)
    python3.13 benchmark.py --books 4            # full-ish day
    python3.13 benchmark.py --books 2 --no-sleep
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from predict_transformer import TransformerLM
from live import (LiveLearner, parse_books, build_vocab, encode_book,
                  BASE_CKPT, PRETRAIN_DOCS, TCFG)

RESULTS = Path("benchmark_results.json")

# ---- FROZEN PROTOCOL (do not change between runs; versions are logged) -----
PROTO = {
    "version": 1,
    "seed": 0,
    "vocab_size": 500,
    "pretrain_docs": PRETRAIN_DOCS,
    "stream_doc_filter": "kept>=15000 and kept/token>=0.65 and >=100 sents",
    "read_frac": 0.9,
    "max_read_tokens": 12000,     # fixed per-book token cap for reading
    "memory_max_items": 50000,    # cap on episodic episodes (oldest dropped) — keeps
                                  # O(N) similarity queries bounded and VRAM safe
    "test_sents": 200,            # cap on held-out last-10% test sentences
    "recall_sents": 100,          # cap on read sentences for verbatim recall
    "alpha": 0.2, "k": 16, "temp": 0.08,
    "recall_mode": {"k": 1, "temp": 0.01, "alpha": 0.8, "exact_thresh": 2.0},
    "sleep": {"steps": 60, "lr": 3e-5, "batch": 8, "old_ratio": 4,
              "surprise_frac": 0.4, "tol": 0.005},
    "old_val_sents": 600,
    "base_ckpt": str(BASE_CKPT),
}


def load_model(device):
    ck = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    vocab_sz = len(ck["state"]["tok.weight"]) - 1
    model = TransformerLM(vocab_sz, ck["cfg"])
    model.load_state_dict(ck["state"])
    return model.to(device)


def build_data():
    """Deterministic data split (same as live.py main, with fixed caps)."""
    books = parse_books()
    pretrain_books, stream_books = books[:PRETRAIN_DOCS], books[PRETRAIN_DOCS:]
    vocab, w2i = build_vocab(pretrain_books)
    pre_train, pre_val = [], []
    for b in pretrain_books:
        eb = encode_book(b, w2i)
        if len(eb) < 5:
            continue
        k = int(len(eb) * 0.9)
        pre_train += eb[:k]
        pre_val += eb[k:]
    stream_enc = []
    for b in stream_books:
        eb = encode_book(b, w2i)
        tok = sum(map(len, b))
        kept = sum(len(s) for s in eb)
        if len(eb) >= 100 and kept >= 15000 and kept / max(tok, 1) >= 0.65:
            stream_enc.append(eb)
    return vocab, pre_train, pre_val, stream_enc


def split_book(book):
    """Frozen per-book split: read = first 90% (token-capped), test = last 10%."""
    n = len(book)
    k = max(1, int(n * PROTO["read_frac"]))
    read, tot = [], 0
    for s in book[:k]:
        if tot >= PROTO["max_read_tokens"]:
            break
        read.append(s)
        tot += len(s)
    test = book[k:k + PROTO["test_sents"]]
    return read, test, tot


def sharp_recall(live, read):
    saved = (live.k, live.temp, live.alpha, live.exact_thresh)
    live.k = PROTO["recall_mode"]["k"]
    live.temp = PROTO["recall_mode"]["temp"]
    live.alpha = PROTO["recall_mode"]["alpha"]
    live.exact_thresh = PROTO["recall_mode"]["exact_thresh"]
    rb, rc, _ = live.test_book(read[:PROTO["recall_sents"]], use_memory=True)
    live.k, live.temp, live.alpha, live.exact_thresh = saved
    return rb, rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", type=int, default=4, help="number of stream books")
    ap.add_argument("--no-sleep", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default=str(RESULTS))
    # ---- opt-in sleep overrides (defaults = frozen PROTO["sleep"], bit-identical run) ----
    ap.add_argument("--sleep-steps", type=int, default=None)
    ap.add_argument("--sleep-lr", type=float, default=None)
    ap.add_argument("--sleep-batch", type=int, default=None)
    ap.add_argument("--sleep-old-ratio", type=int, default=None)
    ap.add_argument("--sleep-surprise-frac", type=float, default=None)
    ap.add_argument("--sleep-adapt-blocks", type=int, default=None,
                    help="layer-selective sleep: adapt only top k blocks + ln_f + head")
    ap.add_argument("--sleep-anchor", type=float, default=0.0,
                    help="L2-SP anchor weight toward pre-sleep weights (0 = off)")
    ap.add_argument("--sleep-old-weight", type=float, default=None,
                    help="true old:new rehearsal weight w in (1-w)*CE(new)+w*CE(old); None = legacy alternating loop")
    ap.add_argument("--sleep-replay-priority", type=float, default=None,
                    help="affect/drive replay quota multiplier (1.0 neutral)")
    ap.add_argument("--sleep-tol", type=float, default=None,
                    help="old-knowledge rollback tolerance (fraction; PROTO uses 0.005)")
    ap.add_argument("--sleep-rng-seed", type=int, default=None,
                    help="seed for the sleep batch-sampling RNG (default: continue caller RNG)")
    # ---- opt-in semantic third term (uses all episodes in live.memory) ----
    ap.add_argument("--sem-betas", type=str, default=None,
                    help="comma list of semantic third-term weights b to sweep, e.g. 0.05,0.1,0.2")
    ap.add_argument("--sem-lam", type=float, default=0.25, help="SemanticStore context smoothing lam")
    ap.add_argument("--sem-select-q", type=float, default=0.25,
                    help="SemanticStore surprise quantile selection (top/bottom q)")
    ap.add_argument("--sem-save", type=str, default=None,
                    help="save the multi-book SemanticStore to this path")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(PROTO["seed"])
    random.seed(PROTO["seed"])
    t_start = time.time()

    vocab, pre_train, pre_val, stream_enc = build_data()
    old_val = pre_val[:PROTO["old_val_sents"]]
    n_books = min(args.books, len(stream_enc))
    print(f"[bench v{PROTO['version']}] device={device} vocab={len(vocab)} "
          f"stream_books={len(stream_enc)} running={n_books} "
          f"max_read_tokens={PROTO['max_read_tokens']} old_val={len(old_val)} sents")

    model = load_model(device)
    live = LiveLearner(model, vocab, device, alpha=PROTO["alpha"], k=PROTO["k"],
                       temp=PROTO["temp"])
    live.memory.max_items = PROTO["memory_max_items"]
    live.prepare_old_replay(pre_train)
    model.eval()
    old_before, _, n_old = live.test_book(old_val, use_memory=False)
    print(f"[old-knowledge] pretrain val top-1 (base): {old_before*100:.2f}% "
          f"on {n_old} tokens")

    out = {"protocol": dict(PROTO), "device": str(device),
           "old_knowledge": {"before": round(old_before, 5), "tokens": int(n_old),
                             "sents": len(old_val)},
           "books": [], "sleep": None}

    all_test = []
    for bi in range(n_books):
        book = stream_enc[bi]
        read, test, tot = split_book(book)
        t0 = time.time()
        base_pre, _, ntest = live.test_book(test, use_memory=True)
        st = live.read_book(read, write=True)
        base_post, ep_post, _ = live.test_book(test, use_memory=True)
        rb, rc = sharp_recall(live, read) if len(read) >= PROTO["recall_sents"] else (None, None)
        drives = live.update_drives(st, accuracy=ep_post, novelty=1.0)
        rec = {
            "book": bi + 1, "read_tokens": int(tot), "test_tokens": int(ntest),
            "test_sents": len(test),
            "base_test_pre": round(base_pre, 4),
            "base_test": round(base_post, 4),
            "episodic_test": round(ep_post, 4),
            "episodic_adv_pt": round((ep_post - base_post) * 100, 3),
            "recall_base": round(rb, 4) if rb is not None else None,
            "recall_episodic": round(rc, 4) if rc is not None else None,
            "mean_surprise": round(st["surprise_sum"] / max(st["n"], 1), 4),
            "episodes": len(live.memory),
            "drives": drives,
            "seconds": round(time.time() - t0, 1),
        }
        out["books"].append(rec)
        all_test.extend(test)
        print(f"  book {bi+1}: read {tot} tok, test {ntest} tok | base {base_pre*100:.1f}% -> "
              f"{base_post*100:.1f}% | episodic {ep_post*100:.1f}% "
              f"({rec['episodic_adv_pt']:+.2f} pt) | recall {rec['recall_base']} -> "
              f"{rec['recall_episodic']} | surprise {rec['mean_surprise']:.3f} | "
              f"episodes {rec['episodes']} | {rec['seconds']}s")

    if args.sem_betas and all_test:
        # ---- multi-book slow semantic store + p_semantic third term (opt-in) ----
        from semantic_store import SemanticStore
        t0 = time.time()
        sem = SemanticStore(len(vocab), lam=args.sem_lam, select_q=args.sem_select_q)
        sem_info = sem.consolidate(live.memory.vals.detach().cpu(),
                                   live.memory.surprises.detach().cpu())
        sem_eval = sem.evaluate(all_test, sweep=[0.05, 0.1, 0.2, 0.3, 0.5])
        betas = [float(x) for x in args.sem_betas.split(",") if x.strip()]
        live.sem_store = sem
        live.sem_beta = 0.0
        base_all, ep_only, n_all = live.test_book(all_test, use_memory=True)
        ep_sem = {}
        for b in betas:
            live.sem_beta = b
            ep_sem[str(b)] = round(live.test_book(all_test, use_memory=True)[1], 5)
        live.sem_beta = 0.0
        live.sem_store = None
        out["semantic"] = {
            "books_in_store": n_books, "store": sem_info,
            "store_eval_on_new": sem_eval,
            "n_test_tokens": int(n_all),
            "test_base_all": round(base_all, 5),
            "test_episodic_all": round(ep_only, 5),
            "test_episodic_plus_semantic": ep_sem,
            "sem_lam": args.sem_lam, "seconds": round(time.time() - t0, 1),
        }
        if args.sem_save:
            sem.save(args.sem_save, extra={"books": n_books, "episodes": len(live.memory),
                                           "benchmark_proto": PROTO["version"]})
            out["semantic"]["saved"] = str(args.sem_save)
        print(f"[semantic] multi-book store from {sem_info['n_positions']} episodes "
              f"({sem_info['n_selected']} selected, {sem_info['n_transitions']} transitions) | "
              f"store-alone top-1 raw {sem_eval['top1_raw']*100:.2f}% sem {sem_eval['top1_sem']*100:.2f}% | "
              f"base {base_all*100:.2f}% | episodic {ep_only*100:.2f}% | "
              f"+sem: { {k: round(v*100, 2) for k, v in ep_sem.items()} } | "
              f"{out['semantic']['seconds']}s", flush=True)

    if not args.no_sleep and all_test:
        sl = PROTO["sleep"]
        steps = args.sleep_steps if args.sleep_steps is not None else sl["steps"]
        lr = args.sleep_lr if args.sleep_lr is not None else sl["lr"]
        batch = args.sleep_batch if args.sleep_batch is not None else sl["batch"]
        old_ratio = args.sleep_old_ratio if args.sleep_old_ratio is not None else sl["old_ratio"]
        sfrac = (args.sleep_surprise_frac if args.sleep_surprise_frac is not None
                 else sl["surprise_frac"])
        tol = args.sleep_tol if args.sleep_tol is not None else sl["tol"]
        prio = args.sleep_replay_priority if args.sleep_replay_priority is not None else 1.0
        overrides = {
            "steps": steps, "lr": lr, "batch": batch, "old_ratio": old_ratio,
            "surprise_frac": sfrac, "tol": tol, "replay_priority": prio,
            "adapt_blocks": args.sleep_adapt_blocks, "anchor": args.sleep_anchor,
            "old_weight": args.sleep_old_weight, "rng_seed": args.sleep_rng_seed,
        }
        is_default = (steps == sl["steps"] and lr == sl["lr"] and batch == sl["batch"]
                      and old_ratio == sl["old_ratio"] and sfrac == sl["surprise_frac"]
                      and tol == sl["tol"] and prio == 1.0
                      and args.sleep_adapt_blocks is None and args.sleep_anchor == 0.0
                      and args.sleep_old_weight is None and args.sleep_rng_seed is None)
        t0 = time.time()
        if is_default:
            r = live.sleep(old_val, all_test, steps=sl["steps"], lr=sl["lr"],
                           batch=sl["batch"], old_ratio=sl["old_ratio"],
                           surprise_frac=sl["surprise_frac"], tol=sl["tol"],
                           device=device)
        else:
            kw = {}
            if args.sleep_rng_seed is not None:
                kw["rng_seed"] = args.sleep_rng_seed
            r = live.sleep(old_val, all_test, steps=steps, lr=lr, batch=batch,
                           old_ratio=old_ratio, surprise_frac=sfrac, tol=tol,
                           device=device, adapt_blocks=args.sleep_adapt_blocks,
                           replay_priority=prio, anchor=args.sleep_anchor,
                           old_weight=args.sleep_old_weight, **kw)
            r["off_protocol_overrides"] = overrides
            out["sleep_overrides"] = overrides
        r["seconds"] = round(time.time() - t0, 1)
        r["old_delta_pt"] = round((r["old_base_after"] - r["old_base_before"]) * 100, 3)
        r["new_delta_pt"] = round((r["new_base_after"] - r["new_base_before"]) * 100, 3)
        out["sleep"] = r
        print(f"[sleep] {r['steps']} steps, {r['new_blocks']} new + {r['old_blocks']} old blocks | "
              f"old-base {r['old_base_before']*100:.2f}% -> {r['old_base_after']*100:.2f}% "
              f"({r['old_delta_pt']:+.2f} pt) | new-base {r['new_base_before']*100:.2f}% -> "
              f"{r['new_base_after']*100:.2f}% ({r['new_delta_pt']:+.2f} pt) | "
              f"accepted={r['accepted']} | {r['seconds']}s")

    books_rec = out["books"]
    n = len(books_rec)
    summary = {
        "books": n,
        "base_test_mean": round(sum(b["base_test"] for b in books_rec) / max(n, 1), 4),
        "episodic_test_mean": round(sum(b["episodic_test"] for b in books_rec) / max(n, 1), 4),
        "episodic_adv_pt_mean": round(sum(b["episodic_adv_pt"] for b in books_rec) / max(n, 1), 3),
        "recall_base_mean": round(sum(b["recall_base"] for b in books_rec if b["recall_base"] is not None)
                                  / max(sum(1 for b in books_rec if b["recall_base"] is not None), 1), 4)
        if any(b["recall_base"] is not None for b in books_rec) else None,
        "recall_episodic_mean": round(sum(b["recall_episodic"] for b in books_rec if b["recall_episodic"] is not None)
                                      / max(sum(1 for b in books_rec if b["recall_episodic"] is not None), 1), 4)
        if any(b["recall_episodic"] is not None for b in books_rec) else None,
        "total_seconds": round(time.time() - t_start, 1),
        "sleep": ("skipped" if out["sleep"] is None else {
            "old_delta_pt": out["sleep"]["old_delta_pt"],
            "new_delta_pt": out["sleep"]["new_delta_pt"],
            "accepted": out["sleep"]["accepted"]}),
    }
    out["summary"] = summary
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[summary] {json.dumps(summary)}")
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()
