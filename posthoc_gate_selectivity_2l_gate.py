#!/usr/bin/env python3
"""Post-hoc gate-selectivity evaluation for 2L gate-feature arms (+ parent 2l-p1).

Feeds recall_far prompts (frozen 8k dev ruler v1) under four context conditions:
  true        -- the task's real held-out context
  wrong_book  -- another task's context from a different book, closest length (deterministic)
  shuffled    -- same token ids permuted (same length/multiset), rng seed 20261224
  random_ids  -- uniform random token ids in [0, vocab), same length

For each plastic layer / head: mean learned gate eta over all context tokens and at the final
(token before answer) position, plus (for gate-feature arms) feature means.  Reports
Delta(true - control) per head with 29-book cluster bootstrap 95% CIs (2000 resamples,
seed 1234).  Diagnostic only; reads the frozen dev ruler v1, never mutates it.

Usage: python3.13 posthoc_gate_selectivity_2l_gate.py --budget fast [--arms 2l-p1 p1_gate5x ...]
       [--per-book 4] [--force] [--device cuda]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plastic_8k as p8  # noqa: E402
import plastic_8k_2l as m2  # noqa: E402
import plastic_8k_2l_gate as g  # noqa: E402

OUT_DIR = HERE / "runs" / "plastic_8k_2l_gate" / "gate_selectivity"
DEFAULT_ARMS = ["2l-p1", "p1_gate5x", "p1_gate10x", "p1_gate5x_noneg"]
N_BOOT = 2000
BOOT_SEED = 1234


def load_tasks(per_book: int):
    tasks, meta, by_fam, tsha = p8.load_dev_tasks()
    rf = by_fam["recall_far"]
    by_book = {}
    for t in rf:
        by_book.setdefault(t["book"], []).append(t)
    out = []
    for b in sorted(by_book):
        out.extend(by_book[b][:per_book])
    if not out:
        raise RuntimeError("no recall_far tasks")
    return out, tsha


def pick_wrong(task, all_tasks):
    """Closest-length context from a different book (deterministic; same as parent script)."""
    n = len(task["ids"])
    cands = [t for t in all_tasks if t["book"] != task["book"]]
    cands.sort(key=lambda t: (abs(len(t["ids"]) - n), t["id"]))
    return cands[0] if cands else task


def ckpt_for(budget: str, arm: str) -> Path:
    if arm in g.GATE_ARMS:
        return g.gate_dir(budget, arm) / "ckpt.pt"
    return m2.train_dir(budget, arm) / "ckpt.pt"


def build_for(arm: str, cfg: dict):
    if arm in g.GATE_ARMS:
        return g.build_gate_from_cfg(cfg)
    return m2.build_model_from_cfg(cfg)


def book_ci(per_task_true, per_task_ctrl, H, n_boot=N_BOOT, seed=BOOT_SEED):
    """Per-book mean of paired per-task diffs, 29-book cluster bootstrap -> mean/lo/hi (H,)."""
    books = sorted(set(r["book"] for r in per_task_true))
    rows = []
    for b in books:
        tv = [r for r in per_task_true if r["book"] == b]
        cm = {r["id"]: r for r in per_task_ctrl if r["book"] == b}
        ds = [np.array(r["tok"], dtype=np.float64) - np.array(cm[r["id"]]["tok"], dtype=np.float64)
              for r in tv if r["id"] in cm]
        if ds:
            rows.append(np.mean(ds, axis=0))
    if not rows:
        return None
    M = np.stack(rows).reshape(len(rows), H)
    mean = M.mean(axis=0)
    rng = np.random.default_rng(seed)
    boots = np.stack([M[rng.integers(0, len(M), len(M))].mean(axis=0) for _ in range(n_boot)])
    lo = np.percentile(boots, 2.5, axis=0)
    hi = np.percentile(boots, 97.5, axis=0)
    return mean, lo, hi


def eval_arm(budget, arm, tasks, device, per_book, force=False):
    ckpt_path = ckpt_for(budget, arm)
    if not ckpt_path.exists():
        print(f"[gate-sel] skip {budget}/{arm}: missing {ckpt_path}", flush=True)
        return None
    out_path = OUT_DIR / f"gate_selectivity_2l_gate_{budget}_{arm}.json"
    if out_path.exists() and not force:
        print(f"[gate-sel] exists, loading {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not ck["state"].get("completed", False):
        print(f"[gate-sel] skip {budget}/{arm}: training not completed", flush=True)
        return None
    cfg = ck["config"]
    model = build_for(arm, cfg)
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    is_gate = arm in g.GATE_ARMS
    plastic_refs = [(f"fill:{k}", model.plastic[k]) for k in sorted(model.plastic.keys(), key=lambda z: int(z))]
    plastic_keys = [k for k, _ in plastic_refs]
    layer_H = {k: mod.H for k, mod in plastic_refs}
    conds = ["true", "wrong_book", "shuffled", "random_ids"]
    acc = {c: {k: {"sum": np.zeros(layer_H[k]), "n": 0, "last_sum": np.zeros(layer_H[k]), "last_n": 0,
                   "feat_sum": np.zeros(3), "feat_n": 0, "per_task": []} for k in plastic_keys} for c in conds}
    cap = {}
    handles = []
    for layer_key, mod in plastic_refs:
        if is_gate:
            def mk(layer_key=layer_key, mod=mod):
                def hook(m, args, out):
                    eta = m._last["eta"].detach().float()
                    feats = m._last["feats"].detach().float()
                    B, H, T = eta.shape
                    r = cap.setdefault(layer_key, {"sum": np.zeros(H), "n": 0, "last_sum": np.zeros(H),
                                                   "last_n": 0, "feat_sum": np.zeros(3), "feat_n": 0})
                    r["sum"] += eta.mean(dim=(0, 2)).cpu().numpy().astype(np.float64) * float(B * T)
                    r["n"] += int(B * T)
                    r["last_sum"] += eta[:, :, -1].mean(dim=0).cpu().numpy().astype(np.float64) * float(B)
                    r["last_n"] += int(B)
                    r["feat_sum"] += feats.mean(dim=(0, 1, 2)).cpu().numpy().astype(np.float64) * float(B * T)
                    r["feat_n"] += int(B * T)
                return hook
            handles.append(mod.register_forward_hook(mk()))
        else:
            def mk(layer_key=layer_key, mod=mod):
                def hook(m, args):
                    x = args[0]
                    with torch.no_grad():
                        h = m.ln(x.float())
                        B, T, _ = h.shape
                        H, dk = m.H, m.dk
                        q = m.w_q(h).view(B, T, H, dk).transpose(1, 2)
                        kp = m.w_k(h).view(B, T, H, dk).transpose(1, 2)
                        q = F.normalize(q, dim=-1, eps=1e-6)
                        kk = F.softplus(kp)
                        if m.kwta < dk:
                            topv, topi = kk.topk(m.kwta, dim=-1)
                            kk = torch.zeros_like(kk).scatter_(-1, topi, topv)
                        kn = kk / (kk.norm(dim=-1, keepdim=True) + 1e-6)
                        c = (q * kn).sum(-1)
                        eta = torch.sigmoid(m.gate_a.view(1, H, 1) * c + m.gate_b.view(1, H, 1))
                        r = cap.setdefault(layer_key, {"sum": np.zeros(H), "n": 0, "last_sum": np.zeros(H),
                                                       "last_n": 0, "feat_sum": np.zeros(3), "feat_n": 0})
                        r["sum"] += eta.mean(dim=(0, 2)).cpu().numpy().astype(np.float64) * float(B * T)
                        r["n"] += int(B * T)
                        r["last_sum"] += eta[:, :, -1].mean(dim=0).cpu().numpy().astype(np.float64) * float(B)
                        r["last_n"] += int(B)
                return hook
            handles.append(mod.register_forward_pre_hook(mk()))

    rng = np.random.default_rng(20261224)
    V = int(cfg["vocab_size"])
    t0 = time.time()
    try:
        wrong = [pick_wrong(t, tasks)["ids"] for t in tasks]
        shuffled = []
        for t in tasks:
            ids = list(t["ids"])
            perm = rng.permutation(len(ids))
            shuffled.append([ids[i] for i in perm])
        random_ids = [[int(x) for x in rng.integers(0, V, size=len(t["ids"]))] for t in tasks]
        inputs = {"true": [t["ids"] for t in tasks], "wrong_book": wrong,
                  "shuffled": shuffled, "random_ids": random_ids}
        for cond in conds:
            for ti, t in enumerate(tasks):
                cap.clear()
                ids = inputs[cond][ti]
                seq = torch.tensor([[int(x) for x in ids]], dtype=torch.long, device=device)
                chunks = p8.end_aligned_chunks(len(ids), p8.CTX)
                state = None
                with torch.inference_mode():
                    for (a, b) in chunks:
                        _logits, _h, state, _ls = model.forward_chunk(seq[:, a:b], state=state, flags=None)
                for k in plastic_keys:
                    r = cap.get(k)
                    if r is None:
                        continue
                    a_ = acc[cond][k]
                    a_["sum"] += r["sum"]; a_["n"] += r["n"]
                    a_["last_sum"] += r["last_sum"]; a_["last_n"] += r["last_n"]
                    a_["feat_sum"] += r["feat_sum"]; a_["feat_n"] += r["feat_n"]
                    pm = r["sum"] / max(r["n"], 1)
                    pl = r["last_sum"] / max(r["last_n"], 1)
                    a_["per_task"].append({"id": t["id"], "book": t["book"],
                                           "tok": pm.tolist(), "last": pl.tolist()})
            print(f"[gate-sel] {budget}/{arm} {cond} done ({len(tasks)} tasks, {time.time()-t0:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()

    res = {"schema": "gate_selectivity_2l_gate_v1", "budget": budget, "arm": arm,
           "checkpoint": str(ckpt_path), "train_step": int(ck["state"].get("step", -1)),
           "tasks_sha256": p8.load_dev_tasks()[3], "per_book": per_book, "n_tasks": len(tasks),
           "condition_build": "true; wrong_book=closest-length context from a different book "
                              "(deterministic); shuffled=rng(20261224) permutation per task; "
                              "random_ids=rng(20261224) uniform [0,vocab) same length",
           "conditions": {}, "comparisons": {}, "layers": plastic_keys,
           "elapsed_s": round(time.time() - t0, 1)}
    for cond in conds:
        res["conditions"][cond] = {}
        for k in plastic_keys:
            a_ = acc[cond][k]
            rec = {"gate_mean_all_tokens_per_head": np.round(a_["sum"] / max(a_["n"], 1), 6).tolist(),
                   "gate_mean_last_token_per_head": np.round(a_["last_sum"] / max(a_["last_n"], 1), 6).tolist(),
                   "n_tokens": int(a_["n"])}
            if is_gate:
                rec["feature_means_all_tokens"] = {
                    "cos_qm": round(float(a_["feat_sum"][0] / max(a_["feat_n"], 1)), 6),
                    "l2_qm": round(float(a_["feat_sum"][1] / max(a_["feat_n"], 1)), 6),
                    "cos_qk": round(float(a_["feat_sum"][2] / max(a_["feat_n"], 1)), 6)}
            res["conditions"][cond][k] = rec
    for ctrl in ("wrong_book", "shuffled", "random_ids"):
        res["comparisons"][ctrl] = {}
        for k in plastic_keys:
            H = layer_H[k]
            d = {"mean_delta_tok_per_head": None, "mean_delta_last_per_head": None,
                 "book_ci_tok": None, "book_ci_last": None}
            tt = acc["true"][k]["per_task"]; cc = acc[ctrl][k]["per_task"]
            for field in ("tok", "last"):
                bci = book_ci(tt, cc, H)
                if bci is not None:
                    mean, lo, hi = bci
                    d[f"mean_delta_{field}_per_head"] = np.round(mean, 6).tolist()
                    d[f"book_ci_{field}"] = {
                        "mean": np.round(mean, 6).tolist(),
                        "lo": np.round(lo, 6).tolist(), "hi": np.round(hi, 6).tolist(),
                        "n_books": int(len(set(r["book"] for r in tt))),
                        "excludes_zero_per_head": [bool(lo[h] > 0 or hi[h] < 0) for h in range(H)],
                        "positive_ci_per_head": [bool(lo[h] > 0) for h in range(H)]}
            res["comparisons"][ctrl][k] = d

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[gate-sel] wrote {out_path} ({res['elapsed_s']}s)", flush=True)
    for k in plastic_keys:
        c = res["comparisons"]["wrong_book"][k]
        s = res["comparisons"]["shuffled"][k]
        print(f"[gate-sel] {arm} {k}: true={res['conditions']['true'][k]['gate_mean_all_tokens_per_head']} "
              f"wb={res['conditions']['wrong_book'][k]['gate_mean_all_tokens_per_head']} "
              f"Δwb={c['mean_delta_tok_per_head']} ci={c['book_ci_tok'] and (c['book_ci_tok']['lo'], c['book_ci_tok']['hi'])} "
              f"Δsh={s['mean_delta_tok_per_head']} ci={s['book_ci_tok'] and (s['book_ci_tok']['lo'], s['book_ci_tok']['hi'])}",
              flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", default="fast", choices=("fast", "mid", "full"))
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    ap.add_argument("--per-book", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tasks, tsha = load_tasks(args.per_book)
    print(f"[gate-sel] tasks={len(tasks)} books={len(set(t['book'] for t in tasks))} sha256={tsha[:16]} "
          f"budget={args.budget}", flush=True)
    out = []
    for arm in args.arms:
        r = eval_arm(args.budget, arm, tasks, device, args.per_book, force=args.force)
        if r is not None:
            out.append(r)
    print(f"[gate-sel] DONE {len(out)} arm results", flush=True)


if __name__ == "__main__":
    main()
