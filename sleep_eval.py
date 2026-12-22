"""sleep_eval.py — bounded test for item D: layer-selective sleep + semantic consolidation.

Uses the frozen benchmark v1 reading protocol (benchmark.PROTO) on stream book(s)
of corpus_big.txt with live_base.pt untouched on disk (model lives in memory only).

Steps
  1. read the book's first 90% (12k token cap) into EpisodicMemory, test held-out last 10%
  2. semantic consolidation: distil high-surprise OR high-confidence episodes into
     semantic_store.SemanticStore, evaluate on the held-out test sents vs the
     plain bigram over ALL read tokens (same context = previous token)
  3. sleep 60 steps lr 3e-5 in three variants, each from the same snapshot:
        all   : adapt the whole model (default, baseline)
        top1  : freeze lower blocks, adapt only top-1 block + ln_f + tied head
        top2  : freeze lower blocks, adapt top-2 blocks + ln_f + tied head
     The top1 variant also receives semantic=SemanticStore() (tests the sleep hook).

Writes sleep_results.json. Never writes a model checkpoint.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from live import LiveLearner
from semantic_store import SemanticStore
import benchmark as B

OUT = Path("sleep_results.json")
SEM_PATH = Path("semantic_store.pt")


def bigram_labels(stream, sents):
    """(ctx, tgt) pairs on held-out sentences; context = previous token."""
    ctx, tgt = [], []
    for s in sents:
        for a, b in zip(s[:-1], s[1:]):
            ctx.append(int(a)); tgt.append(int(b))
    return torch.tensor(ctx), torch.tensor(tgt)


def acc_table(T, ctx, tgt):
    p = T / T.sum(-1, keepdim=True).clamp_min(1e-9)
    return float((p[ctx].argmax(-1) == tgt).float().mean()) if len(ctx) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", type=int, default=1)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--doses", type=str, default="60:3e-5,120:1e-4",
                    help="comma list of steps:lr sleep doses tested from the same snapshot")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(B.PROTO["seed"]); random.seed(B.PROTO["seed"])
    t_start = time.time()

    def gpu_sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    gpu_clock = [0.0]

    def mark():
        gpu_sync()
        return time.time()

    vocab, pre_train, pre_val, stream_enc = B.build_data()
    old_val = pre_val[:B.PROTO["old_val_sents"]]
    n_books = min(args.books, len(stream_enc))
    V = len(vocab)
    model = B.load_model(device)
    live = LiveLearner(model, vocab, device, alpha=B.PROTO["alpha"], k=B.PROTO["k"],
                       temp=B.PROTO["temp"])
    live.memory.max_items = B.PROTO["memory_max_items"]
    live.prepare_old_replay(pre_train)
    model.eval()
    total_params = int(sum(p.numel() for p in model.parameters()))

    t0 = mark()
    old_before, _, n_old = live.test_book(old_val, use_memory=False)
    gpu_clock[0] += time.time() - t0
    print(f"[old-knowledge] base {old_before*100:.2f}% on {n_old} tok | model params {total_params}", flush=True)

    out = {"protocol_version": B.PROTO["version"], "device": str(device),
           "model_params": total_params,
           "old_knowledge_before": round(old_before, 5), "books": []}
    all_test = []
    t_all = 0.0
    for bi in range(n_books):
        book = stream_enc[bi]
        read, test, tot = B.split_book(book)
        t0 = mark()
        base_pre, _, ntest = live.test_book(test, use_memory=True)
        st = live.read_book(read, write=True)
        base_post, ep_post, _ = live.test_book(test, use_memory=True)
        dt = time.time() - t0; t_all += dt; gpu_clock[0] += dt
        rec = {"book": bi + 1, "read_tokens": int(tot), "test_tokens": int(ntest),
               "base_test": round(base_post, 4), "episodic_test": round(ep_post, 4),
               "episodic_adv_pt": round((ep_post - base_post) * 100, 3),
               "episodes": len(live.memory), "seconds": round(dt, 1)}
        out["books"].append(rec); all_test.extend(test)
        print(f"  book {bi+1}: read {tot} tok -> {len(live.memory)} episodes | base {base_pre*100:.1f}% -> "
              f"{base_post*100:.1f}% | episodic {ep_post*100:.1f}% ({rec['episodic_adv_pt']:+.2f} pt) | {dt:.1f}s", flush=True)

    # ---------------- semantic consolidation (CPU) + held-out measurement ----
    t0 = time.time()
    ctx, tgt = bigram_labels(live.memory.vals.cpu(), all_test)
    T_all = torch.zeros(V, V)
    v = live.memory.vals.cpu().long()
    if len(v) > 1:
        T_all.index_put_((v[:-1], v[1:]), torch.ones(len(v) - 1), accumulate=True)
    bigram_all = acc_table(T_all, ctx, tgt)
    T_uni = T_all.sum(0, keepdim=True).expand(V, V).clone()
    unigram = acc_table(T_uni, ctx, tgt)
    sem = SemanticStore(V)
    sem_info = sem.consolidate(live.memory.vals.cpu(), live.memory.surprises.cpu())
    sem_eval = sem.evaluate(all_test, sweep=[0.05, 0.1, 0.2, 0.3, 0.5])
    sem_eval_out = sem.evaluate(all_test, mode="out")
    sem.save(SEM_PATH, extra={"episodes": len(live.memory), "book": 1})
    out["semantic"] = {"consolidate": sem_info, "eval": sem_eval,
                       "eval_out_smooth": sem_eval_out,
                       "bigram_all_read_tokens": round(bigram_all, 5),
                       "unigram": round(unigram, 5),
                       "n_test_pairs": int(len(ctx)), "cpu_seconds": round(time.time() - t0, 1)}
    print(f"[semantic] selected {sem_info['n_selected']}/{sem_info['n_positions']} episodes "
          f"({sem_info['select_frac']*100:.1f}%, hi {sem_info['hi']:.3f} lo {sem_info['lo']:.3f}), "
          f"{sem_info['n_transitions']} transitions | "
          f"held-out top-1: unigram {unigram*100:.1f}% | bigram(all read) {bigram_all*100:.1f}% | "
          f"store raw {sem_eval['top1_raw']*100:.1f}% | sem sweep "
          f"{ {k: round(v*100, 1) for k, v in sem_eval['top1_sem_sweep'].items()} } "
          f"| {time.time()-t0:.1f}s", flush=True)

    # ---------------- sleep variants from the same snapshot -----------------
    snap = {k: vv.detach().clone() for k, vv in model.state_dict().items()}
    sl = B.PROTO["sleep"]
    doses = [tuple(float(x) for x in d.split(":")) for d in args.doses.split(",")]
    out["sleep"] = {}
    for steps_d, lr_d in doses:
        steps_d, lr_d = int(steps_d), float(lr_d)
        variants = {}
        for name, adapt in (("all", None), ("top1", 1), ("top2", 2)):
            model.load_state_dict(snap)
            t0 = mark()
            r = live.sleep(old_val, all_test, steps=steps_d, lr=lr_d, batch=sl["batch"],
                           old_ratio=sl["old_ratio"], surprise_frac=sl["surprise_frac"],
                           tol=sl["tol"], device=device, adapt_blocks=adapt,
                           semantic=(SemanticStore(V) if name == "top1" else None))
            dt = time.time() - t0; gpu_clock[0] += dt
            r["seconds"] = round(dt, 1)
            r["old_delta_pt"] = round((r["old_base_after"] - r["old_base_before"]) * 100, 3)
            r["new_delta_pt"] = round((r["new_base_after"] - r["new_base_before"]) * 100, 3)
            r["raw_old_delta_pt"] = round((r["raw_old_after"] - r["old_base_before"]) * 100, 3)
            r["raw_new_delta_pt"] = round((r["raw_new_after"] - r["new_base_before"]) * 100, 3)
            r["trainable_frac"] = round(r["trainable_params"] / max(total_params, 1), 4)
            variants[name] = r
            print(f"[sleep {steps_d}@{lr_d:g} {name}] trainable {r['trainable_frac']*100:.1f}% | "
                  f"old raw {r['old_base_before']*100:.2f}% -> {r['raw_old_after']*100:.2f}% "
                  f"({r['old_delta_pt']:+.2f} pt) | new raw {r['new_base_before']*100:.2f}% -> "
                  f"{r['raw_new_after']*100:.2f}% ({r['new_delta_pt']:+.2f} pt) | "
                  f"accepted={r['accepted']} | {dt:.1f}s", flush=True)
            if r.get("semantic"):
                se = r["semantic"]["eval"]
                print(f"    sleep-hook semantic: selected {r['semantic']['n_selected']}, "
                      f"raw {se['top1_raw']*100:.1f}% sem(ctx) {se['top1_sem']*100:.1f}%", flush=True)
        out["sleep"][f"{steps_d}steps_lr{lr_d:g}"] = variants
    model.load_state_dict(snap)
    out["gpu_seconds"] = round(gpu_clock[0], 1)
    out["wall_seconds"] = round(time.time() - t_start, 1)
    out["seconds"] = {"old_eval_plus_reading": round(t_all, 1)}
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[done] wrote {args.out} | gpu~{gpu_clock[0]:.1f}s wall {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
