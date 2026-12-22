"""gate_eval.py — item C: learned memory gate vs fixed alpha (bounded test).

Fits a small logistic gate (`live.MemoryGate`) over per-position diagnostics
(top-1 cosine similarity to the episodic neighbours, similarity margin,
base entropy, base top1-top2 margin, episodic top-1 mass, episodic entropy,
agree) that outputs a per-position blend weight
    alpha_t = alpha_lo + (alpha_max - alpha_lo) * sigmoid(w·f_t + b)
replacing the fixed alpha=0.2 in `LiveLearner._mix`. Weights are fit on
positions from one stream book and evaluated cross-book on the other against:
base only, fixed alpha=0.2, and the best scalar alpha chosen on the training
fold. Pre-specified gate variants (floor/ceiling on alpha, feature subsets,
objective: CE of the mix vs smooth top-1 margin) are compared; the variant is
selected per fold on the TRAIN fold's top-1 only (no eval peeking). The sharp
exact-recall path is untouched (alpha_max <= 0.8).

Protocol: benchmark v1 data split (seed 0, V=500, read cap 12k tokens/book,
test = held-out last 10% capped at 200 sents), first `--books 2` stream books.
No checkpoints are modified; writes `gate_results.json`, `memory_gate.json`
(pooled gate, opt-in via LiveLearner(gate=MemoryGate.load("memory_gate.json")))
and `gate_positions.pt` (saved positions for offline analysis, no GPU needed).

Usage:
    python3.13 gate_eval.py --books 2
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from benchmark import PROTO, load_model, build_data, split_book
from live import LiveLearner, MemoryGate, GATE_FEATURES

RESULTS = Path("gate_results.json")
GATE_FILE = Path("memory_gate.json")
POSITIONS = Path("gate_positions.pt")
SCALARS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)

# Pre-specified gate variants:
# (name, alpha_lo, alpha_hi, feature columns or None, objective, alpha_init)
# feature columns: 0 max_sim, 1 sim_margin, 2 base_entropy, 3 base_margin,
#                  4 mem_top1, 5 mem_entropy, 6 agree
# ce = cross-entropy of the mixed distribution; margin = smooth 0-1 (top-1) surrogate.
VARIANTS = [
    ("ce_lo0.2_hi0.8_all", 0.2, 0.8, None, "ce", 0.2),
    ("margin_lo0.0_hi0.8_all", 0.0, 0.8, None, "margin", 0.2),
    ("margin_lo0.0_hi0.8_sim", 0.0, 0.8, (0, 1), "margin", 0.2),
    ("margin_lo0.0_hi0.2_all", 0.0, 0.2, None, "margin", 0.1),
    ("margin_lo0.0_hi0.2_sim", 0.0, 0.2, (0, 1), "margin", 0.1),
    ("margin_lo0.0_hi0.2_sim_agree", 0.0, 0.2, (0, 1, 6), "margin", 0.1),
    ("margin_lo0.2_hi0.8_all", 0.2, 0.8, None, "margin", 0.2),
    ("margin_lo0.2_hi0.8_sim_agree", 0.2, 0.8, (0, 1, 6), "margin", 0.2),
    ("margin_lo0.2_hi0.5_sim", 0.2, 0.5, (0, 1), "margin", 0.25),
    ("margin_lo0.2_hi0.5_all", 0.2, 0.5, None, "margin", 0.25),
]
AGREE_COL = GATE_FEATURES.index("agree")


@torch.no_grad()
def collect(live, sents, bs=128):
    """Per-position base probs, episodic probs, gate features and targets."""
    hs, tg, lgs = [], [], []
    for h, t, lg in live.sentence_hidden(sents, bs=bs):
        hs.append(h); tg.append(t); lgs.append(lg)
    h = torch.cat(hs, 0); tgt = torch.cat(tg, 0); lg = torch.cat(lgs, 0)
    mp, exact, st = live.memory.query_probs(
        h, live.V, k=live.k, temp=live.temp, exact_thresh=live.exact_thresh,
        return_maxsim=True)
    feats = MemoryGate.features(lg, mp, st["max_sim"], st["sim_margin"])
    return {"feats": feats.cpu(), "p_base": torch.softmax(lg.float(), -1).cpu(),
            "p_mem": mp.cpu(), "tgt": tgt.cpu(), "max_sim": st["max_sim"].cpu(),
            "sim_margin": st["sim_margin"].cpu(), "h": h.cpu(), "lg": lg.cpu(),
            "n": int(tgt.shape[0])}


def alpha_vec(d, alpha):
    if torch.is_tensor(alpha):
        return alpha.detach().float().cpu()
    return torch.full((d["n"],), float(alpha))


def top1(d, alpha, mask=None):
    if mask is None:
        mask = torch.ones(d["n"], dtype=torch.bool)
    a = alpha_vec(d, alpha)
    if a.dim() == 1 and a.shape[0] == d["n"]:
        a = a[mask]
    mix = (1.0 - a).unsqueeze(1) * d["p_base"][mask] + a.unsqueeze(1) * d["p_mem"][mask]
    return float((mix.argmax(-1) == d["tgt"][mask]).float().mean().item())


def evaluate_fold(train, ev):
    """Fit every variant on the train fold, compare on the eval fold."""
    out = {"n_train": train["n"], "n_eval": ev["n"], "variants": {}}
    best_a, best_tr = None, -1.0
    scalar_table = {}
    for a in SCALARS:
        tr = top1(train, a)
        scalar_table[str(a)] = round(tr, 4)
        if tr > best_tr:
            best_a, best_tr = a, tr
    fits = {}
    for name, lo, hi, cols, obj, init in VARIANTS:
        g = MemoryGate.fit(train["feats"], train["p_base"], train["p_mem"], train["tgt"],
                           alpha_max=hi, alpha_init=init, alpha_lo=lo, cols=cols,
                           l2=1e-3, steps=400, lr=0.1, objective=obj)
        atr = g.alpha(train["feats"]).float()
        aev = g.alpha(ev["feats"]).float()
        out["variants"][name] = {
            "alpha_lo": lo, "alpha_hi": hi, "cols": list(cols) if cols is not None else None,
            "objective": obj, "init": init,
            "w": g.state()["w"], "b": g.state()["b"],
            "train_top1": round(top1(train, atr), 4),
            "eval_top1": round(top1(ev, aev), 4),
            "eval_alpha_mean": round(float(aev.mean()), 4),
            "eval_alpha_min": round(float(aev.min()), 4),
            "eval_alpha_max": round(float(aev.max()), 4),
        }
        fits[name] = (g, aev)
    # select per fold on TRAIN top-1 only (tie-break: fewer features, then higher floor)
    def sel_key(item):
        name, lo, _hi, cols, _obj, _init = item
        v = out["variants"][name]
        return (round(v["train_top1"], 4), -(len(cols) if cols is not None else 7), lo)
    chosen = max(VARIANTS, key=sel_key)
    chosen_name = chosen[0]
    g, aev = fits[chosen_name]
    out["selected_by_train"] = chosen_name
    out["train"] = {
        "base": round(top1(train, 0.0), 4),
        "fixed_0.2": round(top1(train, 0.2), 4),
        "best_scalar": best_a,
        "best_scalar_top1": round(best_tr, 4),
        "gate": round(out["variants"][chosen_name]["train_top1"], 4),
        "scalar_sweep": scalar_table,
    }
    out["eval"] = {
        "base": round(top1(ev, 0.0), 4),
        "fixed_0.2": round(top1(ev, 0.2), 4),
        "best_scalar": best_a,
        "best_scalar_top1": round(top1(ev, best_a), 4),
        "gate": round(top1(ev, aev), 4),
        "gate_alpha_mean": round(float(aev.mean()), 4),
        "best_possible_scalar_on_eval": max(SCALARS, key=lambda a: top1(ev, a)),
        "best_possible_scalar_top1": round(max(top1(ev, a) for a in SCALARS), 4),
        "mem_only": round(top1(ev, 1.0), 4),
    }
    # gate vs fixed 0.2 on the eval fold, paired over positions
    amix = (1.0 - aev).unsqueeze(1) * ev["p_base"] + aev.unsqueeze(1) * ev["p_mem"]
    f02 = 0.8 * ev["p_base"] + 0.2 * ev["p_mem"]
    ok_g = amix.argmax(-1) == ev["tgt"]
    ok_f = f02.argmax(-1) == ev["tgt"]
    out["eval"]["gate_wins_fixed0.2"] = int((ok_g & ~ok_f).sum())
    out["eval"]["gate_loses_fixed0.2"] = int((~ok_g & ok_f).sum())
    return out, g


def diagnostics(d):
    """Oracle and bin analysis of where the episodic blend helps (CPU only)."""
    out = {}
    best = None
    for a in SCALARS:
        av = torch.full((d["n"],), a)
        ok = (((1 - av).unsqueeze(1) * d["p_base"] + av.unsqueeze(1) * d["p_mem"]).argmax(-1) == d["tgt"])
        best = ok if best is None else (best | ok)
    out["oracle_per_position_top1"] = round(float(best.float().mean()), 4)
    alpha_grid = (0.0, 0.1, 0.2, 0.3, 0.5)
    ms = d["max_sim"]
    qs = torch.quantile(ms, torch.tensor([0.25, 0.5, 0.75])).tolist()
    edges = [-1e9] + qs + [1e9]
    rows = []
    for b in range(4):
        mask = (ms > edges[b]) & (ms <= edges[b + 1])
        row = {"bin": b, "max_sim_lo": None if b == 0 else round(edges[b], 4),
               "max_sim_hi": None if b == 3 else round(edges[b + 1], 4), "n": int(mask.sum())}
        for a in alpha_grid:
            row[f"a{a}"] = round(top1(d, a, mask), 4) if mask.any() else None
        rows.append(row)
    out["max_sim_quartiles"] = rows
    groups = {}
    for name, mask in [("agree", d["feats"][:, AGREE_COL] > 0.5),
                       ("disagree", d["feats"][:, AGREE_COL] <= 0.5)]:
        if mask.any():
            g = {"n": int(mask.sum())}
            for a in alpha_grid:
                g[f"a{a}"] = round(top1(d, a, mask), 4)
            groups[name] = g
    out["agree_split"] = groups
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--books", type=int, default=2)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    assert args.books >= 2, "need >=2 books for a cross-book gate comparison"

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(PROTO["seed"]); random.seed(PROTO["seed"])
    t_start = time.time()
    vocab, pre_train, pre_val, stream_enc = build_data()
    model = load_model(device)
    model.eval()
    live = LiveLearner(model, vocab, device, alpha=PROTO["alpha"], k=PROTO["k"], temp=PROTO["temp"])
    live.memory.max_items = PROTO["memory_max_items"]
    print(f"[gate_eval] device={device} stream_books={len(stream_enc)} books={args.books}")

    data, tests, times = [], [], []
    for bi in range(args.books):
        read, test, tot = split_book(stream_enc[bi])
        t0 = time.time()
        st = live.read_book(read, write=True)
        d = collect(live, test)
        dt = time.time() - t0
        data.append(d); tests.append(test); times.append(round(dt, 1))
        print(f"  book {bi+1}: read {tot} tok -> {len(live.memory)} episodes | test {d['n']} tok "
              f"| base {top1(d, 0.0)*100:.2f}% mem-only {top1(d, 1.0)*100:.2f}% | {dt:.1f}s")

    folds = []
    for tr_i, ev_i in [(0, 1), (1, 0)]:
        res, gate = evaluate_fold(data[tr_i], data[ev_i])
        e, t = res["eval"], res["train"]
        print(f"[fold] fit b{tr_i+1} -> eval b{ev_i+1}: base {e['base']*100:.2f}% | "
              f"fixed0.2 {e['fixed_0.2']*100:.2f}% | best scalar {e['best_scalar']} "
              f"({e['best_scalar_top1']*100:.2f}%) | gate({res['selected_by_train']}) "
              f"{e['gate']*100:.2f}% (alpha mean {e['gate_alpha_mean']:.3f}, "
              f"wins {e['gate_wins_fixed0.2']} loses {e['gate_loses_fixed0.2']})")
        for name, v in res["variants"].items():
            print(f"    {name:30s} train {v['train_top1']*100:5.2f}%  eval {v['eval_top1']*100:5.2f}%"
                  f"  alpha mean {v['eval_alpha_mean']:.3f} [{v['eval_alpha_min']:.3f},{v['eval_alpha_max']:.3f}]")
        folds.append({"train_book": tr_i + 1, "eval_book": ev_i + 1, "result": res,
                      "gate": gate.state(), "_gate_obj": gate})

    # ---- end-to-end check: the gate through LiveLearner._mix (single-shot on the
    # saved positions, so no batch/matmul-chunk numerics) must reproduce the offline top-1
    gate_obj = next(f["_gate_obj"] for f in folds if f["train_book"] == 1)
    d2 = data[1]
    live.gate = gate_obj
    mix = live._mix(d2["lg"].to(device), d2["h"].to(device)).cpu()
    live.gate = None
    wiring_t1 = float((mix.argmax(-1) == d2["tgt"]).float().mean().item())
    expected = folds[0]["result"]["eval"]["gate"]
    wiring = {"book": 2, "n": d2["n"], "live_mix_top1": round(wiring_t1, 4),
              "eval_offline_top1": expected,
              "matches": bool(abs(round(wiring_t1, 4) - expected) < 1e-9)}
    print(f"[wiring] LiveLearner(gate=_mix) on book 2 positions: {wiring_t1*100:.2f}% vs offline "
          f"{expected*100:.2f}% -> matches={wiring['matches']}")
    # note: per-batch test_book() queries differ from a single-shot query only through
    # float32 matmul chunking in EpisodicMemory.query_probs (~1e-6 in sims; ~1-2 positions)

    # ---- pooled gate on both folds' positions (in-sample reference only)
    keys = ("feats", "p_base", "p_mem", "tgt", "max_sim", "sim_margin")
    pooled = {k: torch.cat([d[k] for d in data], 0) for k in keys}
    pooled["n"] = int(len(pooled["tgt"]))
    sel = [f["result"]["selected_by_train"] for f in folds]
    pv = next((v for v in VARIANTS if v[0] == sel[0]), None) if len(set(sel)) == 1 else None
    if pv is None:
        pv = ("margin_lo0.0_hi0.2_all", 0.0, 0.2, None, "margin", 0.1)
    pooled_gate = MemoryGate.fit(pooled["feats"], pooled["p_base"], pooled["p_mem"], pooled["tgt"],
                                 alpha_max=pv[2], alpha_init=pv[5], alpha_lo=pv[1], cols=pv[3],
                                 l2=1e-3, steps=400, lr=0.1, objective=pv[4])
    pa = pooled_gate.alpha(pooled["feats"]).float()
    pooled_res = {
        "n": pooled["n"], "variant": pv[0], "objective": pv[4],
        "base": round(top1(pooled, 0.0), 4),
        "fixed_0.2": round(top1(pooled, 0.2), 4),
        "gate_insample": round(top1(pooled, pa), 4),
        "gate_alpha_mean": round(float(pa.mean()), 4),
        "w": pooled_gate.state()["w"], "b": pooled_gate.state()["b"],
        "alpha_lo": pooled_gate.alpha_lo, "alpha_max": pooled_gate.alpha_max,
        "feature_means": dict(zip(GATE_FEATURES, [round(float(v), 4) for v in pooled["feats"].mean(0)])),
    }
    pooled_gate.save(GATE_FILE, extra={
        "trained_on": "benchmark v1 stream books 1-2 held-out last-10% positions (in-sample fit)",
        "n_positions": pooled["n"], "metrics": pooled_res})

    # how informative are the features? mean feature values per outcome group
    pb_ok = pooled["p_base"].argmax(-1) == pooled["tgt"]
    pm_ok = pooled["p_mem"].argmax(-1) == pooled["tgt"]
    groups = {}
    for name, mask in [("base_correct", pb_ok), ("mem_correct_base_wrong", pm_ok & ~pb_ok),
                       ("both_wrong", ~pb_ok & ~pm_ok)]:
        if mask.any():
            groups[name] = {"n": int(mask.sum()),
                            "mean": dict(zip(GATE_FEATURES, [round(float(v), 4)
                                                              for v in pooled["feats"][mask].mean(0)]))}

    diag = diagnostics(pooled)
    print(f"[diag] oracle per-position alpha top-1 {diag['oracle_per_position_top1']*100:.2f}% "
          f"vs fixed0.2 {pooled_res['fixed_0.2']*100:.2f}%")
    for row in diag["max_sim_quartiles"]:
        print("   max_sim bin", row)
    print("   agree split", diag["agree_split"])

    torch.save({"books": args.books, "n": pooled["n"],
                "feats": pooled["feats"], "tgt": pooled["tgt"], "max_sim": pooled["max_sim"],
                "sim_margin": pooled["sim_margin"],
                "p_base": pooled["p_base"].half(), "p_mem": pooled["p_mem"].half(),
                "features": list(GATE_FEATURES)}, POSITIONS)

    summary = {
        "mean_eval_base": round(sum(f["result"]["eval"]["base"] for f in folds) / len(folds), 4),
        "mean_eval_fixed_0.2": round(sum(f["result"]["eval"]["fixed_0.2"] for f in folds) / len(folds), 4),
        "mean_eval_best_scalar": round(sum(f["result"]["eval"]["best_scalar_top1"] for f in folds) / len(folds), 4),
        "mean_eval_gate": round(sum(f["result"]["eval"]["gate"] for f in folds) / len(folds), 4),
        "mean_eval_gate_adv_vs_fixed_pt": round(sum(
            (f["result"]["eval"]["gate"] - f["result"]["eval"]["fixed_0.2"]) for f in folds) / len(folds) * 100, 3),
        "selected": sel,
        "wiring_check": wiring,
        "pooled": pooled_res,
        "oracle_per_position_top1": diag["oracle_per_position_top1"],
        "seconds": round(time.time() - t_start, 1),
    }
    out = {
        "protocol": {"benchmark_version": PROTO["version"], "books": args.books, "seed": PROTO["seed"],
                     "alpha_max_override": "per variant", "gate_features": list(GATE_FEATURES),
                     "variants": [{"name": n, "alpha_lo": lo, "alpha_hi": hi, "objective": o,
                                   "cols": list(c) if c is not None else None, "init": i}
                                  for n, lo, hi, c, o, i in VARIANTS],
                     "selection": "per fold on train-fold top-1 only (tie-break: fewer features, higher floor)",
                     "fit": "Adam 400 steps lr 0.1 l2 1e-3 on CE or margin of the mixed distribution"},
        "device": str(device), "book_seconds": times,
        "folds": [{k: v for k, v in f.items() if not k.startswith("_")} for f in folds],
        "pooled_fit": pooled_res, "feature_groups": groups, "diagnostics": diag,
        "summary": summary,
    }
    RESULTS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[summary] {json.dumps(summary)}")
    print(f"[done] wrote {RESULTS}, {GATE_FILE}, {POSITIONS} in {summary['seconds']}s")


if __name__ == "__main__":
    main()
