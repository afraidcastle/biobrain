"""sleep_sweep.py — bounded sleep-consolidation tuning harness on benchmark v1 data.

Mirrors benchmark.py v1 exactly (same PROTO, seed, data split, read protocol),
reads `--books` stream books once, snapshots the model, then runs several
opt-in sleep() variants from that same snapshot so sleep knobs can be compared
cheaply (CPU analyses + bounded GPU runs, <=3 min per invocation).

Each variant is specified on the CLI as
    name:steps:lr:adapt_blocks:old_ratio:surprise_frac:replay_priority
where adapt_blocks=0 means None (whole model, benchmark default).
The reported deltas are the raw base-top-1 changes (old-val 600 sents and the
combined held-out test sentences of the read books), plus the accepted flag
under the protocol tolerance. Never writes a model checkpoint.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from benchmark import PROTO, load_model, build_data, split_book
from live import LiveLearner

OUT = Path("sleep_sweep_results.json")


def parse_variant(s):
    parts = s.split(":")
    if len(parts) not in (7, 8, 9, 10, 11, 12, 13, 14):
        raise SystemExit(f"variant must be name:steps:lr:adapt:old_ratio:sfrac:prio[:anchor[:batch[:old_weight[:select[:early_stop[:eval_every[:rng_seed]]]]]]], got {s}")
    name, steps, lr, adapt, old_ratio, sfrac, prio = parts[:7]
    anchor = float(parts[7]) if len(parts) > 7 else 0.0
    batch = int(parts[8]) if len(parts) > 8 else PROTO["sleep"]["batch"]
    old_weight = float(parts[9]) if len(parts) > 9 else None
    select = parts[10] if len(parts) > 10 else "high"
    early_stop = bool(int(parts[11])) if len(parts) > 11 else False
    eval_every = int(parts[12]) if len(parts) > 12 else 10
    rng_seed = int(parts[13]) if len(parts) > 13 else None
    return {
        "name": name, "steps": int(steps), "lr": float(lr),
        "adapt_blocks": None if adapt == "0" else (int(adapt) if adapt.isdigit() else adapt),
        "old_ratio": int(old_ratio), "surprise_frac": float(sfrac),
        "replay_priority": float(prio), "anchor": anchor, "batch": batch,
        "old_weight": old_weight, "select": select,
        "early_stop": early_stop, "eval_every": eval_every, "rng_seed": rng_seed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", type=int, default=2)
    ap.add_argument("--variant", action="append", default=[])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--device", default=None)
    ap.add_argument("--append", action="store_true",
                    help="append to existing results file (keeps earlier sweeps)")
    args = ap.parse_args()

    variants = [parse_variant(v) for v in args.variant]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(PROTO["seed"]); random.seed(PROTO["seed"])
    t_start = time.time()

    vocab, pre_train, pre_val, stream_enc = build_data()
    old_val = pre_val[:PROTO["old_val_sents"]]
    n_books = min(args.books, len(stream_enc))
    model = load_model(device)
    live = LiveLearner(model, vocab, device, alpha=PROTO["alpha"], k=PROTO["k"],
                       temp=PROTO["temp"])
    live.memory.max_items = PROTO["memory_max_items"]
    live.prepare_old_replay(pre_train)
    model.eval()

    old_before, _, n_old = live.test_book(old_val, use_memory=False)
    all_test, book_recs, diag_read = [], [], []
    for bi in range(n_books):
        read, test, tot = split_book(stream_enc[bi])
        diag_read.extend(read[:80])
        base_pre, _, ntest = live.test_book(test, use_memory=True)
        st = live.read_book(read, write=True)
        base_post, ep_post, _ = live.test_book(test, use_memory=True)
        book_recs.append({"book": bi + 1, "read_tokens": int(tot), "test_tokens": int(ntest),
                          "base_test_pre": round(base_pre, 4), "base_test": round(base_post, 4),
                          "episodic_test": round(ep_post, 4),
                          "episodic_adv_pt": round((ep_post - base_post) * 100, 3)})
        all_test.extend(test)
        print(f"  book {bi+1}: read {tot} tok | base {base_pre*100:.2f}% -> {base_post*100:.2f}% "
              f"| episodic {ep_post*100:.2f}% ({(ep_post-base_post)*100:+.2f} pt) "
              f"| episodes {len(live.memory)}", flush=True)

    ep_mean = sum(b["episodic_test"] for b in book_recs) / len(book_recs)
    base_mean = sum(b["base_test"] for b in book_recs) / len(book_recs)
    snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    replay0 = list(live.replay)
    print(f"[sweep] books={n_books} old-val base {old_before*100:.2f}% | base mean {base_mean*100:.2f}% "
          f"| episodic mean {ep_mean*100:.2f}% | replay blocks {len(replay0)} | variants {len(variants)}",
          flush=True)

    out = {"protocol_version": PROTO["version"], "books": n_books, "device": str(device),
           "old_knowledge_before": round(old_before, 5), "old_val_tokens": int(n_old),
           "base_test_mean": round(base_mean, 5), "episodic_test_mean": round(ep_mean, 5),
           "book_records": book_recs, "variants": []}

    for v in variants:
        model.load_state_dict(snap)
        live.replay = list(replay0)
        torch.manual_seed(1234)          # same batch sampling for every variant
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.synchronize()
        r = live.sleep(old_val, all_test, steps=v["steps"], lr=v["lr"],
                       batch=v["batch"], old_ratio=v["old_ratio"],
                       surprise_frac=v["surprise_frac"], tol=PROTO["sleep"]["tol"],
                       device=device, adapt_blocks=v["adapt_blocks"],
                       replay_priority=v["replay_priority"], anchor=v["anchor"],
                       old_weight=v["old_weight"], select=v["select"], diag_sents=diag_read,
                       early_stop=v["early_stop"], eval_every=v["eval_every"],
                       rng_seed=v["rng_seed"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        rec = dict(v)
        rec.update({
            "new_blocks": r.get("new_blocks"), "old_blocks": r.get("old_blocks"),
            "trainable_params": r.get("trainable_params"),
            "old_before": round(r["old_base_before"], 5),
            "old_after_raw": round(r["raw_old_after"], 5),
            "old_delta_pt_raw": round((r["raw_old_after"] - r["old_base_before"]) * 100, 3),
            "new_before": round(r["new_base_before"], 5),
            "new_after_raw": round(r["raw_new_after"], 5),
            "new_delta_pt_raw": round((r["raw_new_after"] - r["new_base_before"]) * 100, 3),
            "accepted": r["accepted"],
            "old_delta_pt_accepted": round((r["old_base_after"] - r["old_base_before"]) * 100, 3),
            "new_delta_pt_accepted": round((r["new_base_after"] - r["new_base_before"]) * 100, 3),
            "new_vs_episodic_pt": round((r["raw_new_after"] - ep_mean) * 100, 3),
            "new_with_memory": round(r.get("new_with_memory", float("nan")), 5),
            "system_vs_episodic_pt": round((r.get("new_with_memory", float("nan")) - ep_mean) * 100, 3),
            "diag_read_before": round(r["diag_before"], 5) if r.get("diag_before") is not None else None,
            "diag_read_after": round(r["diag_after"], 5) if r.get("diag_after") is not None else None,
            "val_best_top1": r.get("val_best_top1"), "val_evals": r.get("val_evals"),
            "seconds": round(dt, 1),
        })
        out["variants"].append(rec)
        print(f"[{v['name']}] {v['steps']}@{v['lr']:g} adapt={v['adapt_blocks']} old_ratio={v['old_ratio']} "
              f"sfrac={v['surprise_frac']} prio={v['replay_priority']} | "
              f"old raw {r['raw_old_after']*100:.2f}% ({rec['old_delta_pt_raw']:+.2f} pt) | "
              f"new raw {r['raw_new_after']*100:.2f}% ({rec['new_delta_pt_raw']:+.2f} pt) | "
              f"accepted={r['accepted']} | {dt:.1f}s", flush=True)

    out["wall_seconds"] = round(time.time() - t_start, 1)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    p = Path(args.out)
    if args.append and p.exists():
        old = json.loads(p.read_text())
        old.setdefault("runs", []).append(out)
        p.write_text(json.dumps(old, indent=1))
    else:
        p.write_text(json.dumps({"runs": [out]}, indent=1))
    print(f"[done] wrote {p} in {out['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
