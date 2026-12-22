"""gate_quartile_eval.py — CPU-only test of the sharper max_sim-quartile gate rule.

Uses the saved positions of benchmark v1 stream books 1-2 (`gate_positions.pt`,
3556 held-out positions: 1932 from book 1 then 1624 from book 2; pooled fit
diagnostics in gate_results.json reported that only the sharpest max_sim
quartile (>~0.962) prefers alpha=0.3 over the fixed alpha=0.2).

Tested rules (on the same positions, no GPU):
  fixed      alpha = 0.2 everywhere                       (current default)
  quartile   alpha = hi if max_sim > t else 0.2           (sweep t, hi)
  linear_sim alpha = 0.2 + (hi-0.2)*sigmoid(w*(max_sim-mean)/std + b)
             (smooth 1-feature version fitted on the train half only)
Selection is done per fold on the TRAIN half only (book 1 -> book 2 and
book 2 -> book 1); the eval fold is never used to choose t / hi.

Writes gate_quartile_results.json. Never writes a checkpoint.
"""
import json
from pathlib import Path

import torch

POSITIONS = Path("gate_positions.pt")
OUT = Path("gate_quartile_results.json")
BOOK1_N = 1932          # test tokens of stream book 1 in the pooled positions
THRESH = [0.90, 0.93, 0.94, 0.95, 0.955, 0.96, 0.962, 0.965, 0.97, 0.975, 0.98]
HIS = [0.25, 0.3, 0.35, 0.4, 0.5]


def top1(d, alpha, mask=None):
    if not torch.is_tensor(alpha):
        alpha = torch.full((d["n"],), float(alpha))
    alpha = alpha.float()
    if mask is None:
        return float((((1 - alpha).unsqueeze(1) * d["p_base"] + alpha.unsqueeze(1) * d["p_mem"])
                      .argmax(-1) == d["tgt"]).float().mean())
    a = alpha[mask]
    mix = (1 - a).unsqueeze(1) * d["p_base"][mask] + a.unsqueeze(1) * d["p_mem"][mask]
    return float((mix.argmax(-1) == d["tgt"][mask]).float().mean())


def quartile_alpha(d, t, hi):
    return torch.where(d["max_sim"] > t, torch.full_like(d["max_sim"], float(hi)),
                       torch.full_like(d["max_sim"], 0.2))


def main():
    ck = torch.load(POSITIONS, map_location="cpu", weights_only=False)
    n = int(ck["n"])
    d = {"n": n, "feats": ck["feats"].float(), "tgt": ck["tgt"].long(),
         "max_sim": ck["max_sim"].float(), "sim_margin": ck["sim_margin"].float(),
         "p_base": ck["p_base"].float(), "p_mem": ck["p_mem"].float(),
         "features": list(ck.get("features", []))}
    idx = torch.arange(n)
    book1 = idx < BOOK1_N
    book2 = ~book1
    halves = {"b1": book1, "b2": book2}
    assert book2.sum() == n - BOOK1_N

    out = {"n": n, "book1_n": BOOK1_N, "book2_n": int(book2.sum()),
           "fixed_0.2": {}, "fixed_0.0": {}, "rule_table": {}, "folds": {}}
    for name, m in halves.items():
        sub = {"n": int(m.sum()), "p_base": d["p_base"][m], "p_mem": d["p_mem"][m],
               "tgt": d["tgt"][m], "max_sim": d["max_sim"][m]}
        out["fixed_0.2"][name] = round(top1(sub, 0.2), 5)
        out["fixed_0.0"][name] = round(top1(sub, 0.0), 5)
    out["fixed_0.2"]["pooled"] = round(top1(d, 0.2), 5)
    out["fixed_0.0"]["pooled"] = round(top1(d, 0.0), 5)

    # ---- full grid: quartile rule on each half and pooled -------------------
    rows = []
    for t in THRESH:
        for hi in HIS:
            a = quartile_alpha(d, t, hi)
            row = {"t": t, "hi": hi,
                   "frac_above": round(float((d["max_sim"] > t).float().mean()), 4)}
            for name, m in list(halves.items()) + [("pooled", idx >= 0)]:
                sub = {"n": int(m.sum()), "p_base": d["p_base"][m], "p_mem": d["p_mem"][m],
                       "tgt": d["tgt"][m], "max_sim": d["max_sim"][m]}
                row[name] = round(top1(sub, a[m]), 5)
            rows.append(row)
    out["rule_table"] = rows
    best_pooled = max(rows, key=lambda r: r["pooled"])
    out["best_pooled_insample"] = best_pooled
    # in-sample best on each half
    for name in ("b1", "b2"):
        out[f"best_{name}_insample"] = max(rows, key=lambda r: r[name])

    # ---- honest cross-book selection: pick (t, hi) on the train half --------
    for tr, ev in (("b1", "b2"), ("b2", "b1")):
        # tie-break: prefer smaller hi deviation from 0.2, then higher t
        cand = sorted(rows, key=lambda r: (-r[tr], abs(r["hi"] - 0.2), -r["t"]))
        pick = cand[0]
        a = quartile_alpha(d, pick["t"], pick["hi"])
        m = halves[ev]
        sub = {"n": int(m.sum()), "p_base": d["p_base"][m], "p_mem": d["p_mem"][m],
               "tgt": d["tgt"][m], "max_sim": d["max_sim"][m]}
        rule_top = top1(sub, a[m])
        mix_r = ((1 - a[m]).unsqueeze(1) * sub["p_base"] + a[m].unsqueeze(1) * sub["p_mem"])
        mix_f = 0.8 * sub["p_base"] + 0.2 * sub["p_mem"]
        ok_r = mix_r.argmax(-1) == sub["tgt"]
        ok_f = mix_f.argmax(-1) == sub["tgt"]
        out["folds"][f"{tr}->{ev}"] = {
            "train_top1_fixed_0.2": round(pick[tr], 5) if False else round(top1(
                {"n": int(halves[tr].sum()), "p_base": d["p_base"][halves[tr]],
                 "p_mem": d["p_mem"][halves[tr]], "tgt": d["tgt"][halves[tr]]}, 0.2), 5),
            "train_pick": {"t": pick["t"], "hi": pick["hi"], "train_top1": pick[tr]},
            "eval_fixed_0.2": round(top1(sub, 0.2), 5),
            "eval_rule": round(rule_top, 5),
            "eval_delta_pt": round((rule_top - top1(sub, 0.2)) * 100, 3),
            "wins": int((ok_r & ~ok_f).sum()), "loses": int((~ok_r & ok_f).sum()),
        }

    # ---- smooth 1-feature gate (MemoryGate, max_sim only) fitted per fold ----
    try:
        from live import MemoryGate
        for tr, ev in (("b1", "b2"), ("b2", "b1")):
            mt = halves[tr]
            me = halves[ev]
            dt = {"n": int(mt.sum()), "feats": d["feats"][mt], "p_base": d["p_base"][mt],
                  "p_mem": d["p_mem"][mt], "tgt": d["tgt"][mt]}
            de = {"n": int(me.sum()), "feats": d["feats"][me], "p_base": d["p_base"][me],
                  "p_mem": d["p_mem"][me], "tgt": d["tgt"][me]}
            g = MemoryGate.fit(dt["feats"], dt["p_base"], dt["p_mem"], dt["tgt"],
                               alpha_max=0.5, alpha_init=0.2, alpha_lo=0.2, cols=(0,),
                               l2=1e-3, steps=400, lr=0.1, objective="margin")
            at = g.alpha(dt["feats"])
            ae = g.alpha(de["feats"])
            out["folds"][f"{tr}->{ev}"]["linear_sim_gate"] = {
                "w": g.state()["w"], "b": g.state()["b"],
                "train_top1": round(top1(dt, at), 5),
                "eval_top1": round(top1(de, ae), 5),
                "eval_alpha_mean": round(float(ae.mean()), 4),
            }
    except Exception as e:          # pragma: no cover
        out["linear_gate_error"] = repr(e)

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[gate] pooled fixed0.2 {out['fixed_0.2']['pooled']*100:.2f}% | "
          f"b1 {out['fixed_0.2']['b1']*100:.2f}% b2 {out['fixed_0.2']['b2']*100:.2f}%")
    print(f"[gate] best pooled in-sample rule {best_pooled}")
    for k, v in out["folds"].items():
        print(f"[fold {k}] pick {v['train_pick']} | eval fixed {v['eval_fixed_0.2']*100:.2f}% "
              f"vs rule {v['eval_rule']*100:.2f}% ({v['eval_delta_pt']:+.2f} pt; "
              f"wins {v['wins']} loses {v['loses']})"
              + (f" | linear_sim eval {v['linear_sim_gate']['eval_top1']*100:.2f}%"
                 if "linear_sim_gate" in v else ""))
    print(f"[done] wrote {OUT}")


if __name__ == "__main__":
    main()
