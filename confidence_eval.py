"""confidence_eval.py — calibration / self-monitor + abstention evaluation (CPU only).

Uses the saved benchmark v1 positions (`gate_positions.pt`: 3556 held-out
positions of stream books 1-2 with p_base, p_mem, max_sim, sim_margin, tgt)
to evaluate the confidence self-monitor of confidence.py:

  * what is calibrated: P(top-1 of the standard mix (alpha=0.2) is correct)
  * models compared:
      heuristic_peaked   conf = 1 - H(p_base)/log V         (uncalibrated)
      episodic_maxsim    conf = max_sim                      (uncalibrated)
      base_only_logit    logistic on base entropy+margin     (calibrated)
      monitor_all        logistic on all 7 features          (calibrated)
  * metrics: ECE (10 bins), Brier, AUROC, abstention curve
  * validation: cross-book (fit b1 -> eval b2 and b2 -> b1) and 5-fold pooled CV;
    the pooled fit on all 3556 positions is saved as confidence_model.json.

Writes confidence_results.json. Never writes a checkpoint.
"""
import json
from pathlib import Path

import torch

from confidence import (ConfidenceMonitor, CONF_FEATURES, ece, brier, auroc,
                        abstention_curve, norm_entropy, top2_margin)

POSITIONS = Path("gate_positions.pt")
OUT = Path("confidence_results.json")
MODEL = Path("confidence_model.json")
BOOK1_N = 1932
THRS = (0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30)


def metrics(name, conf, correct, bins=10):
    e, rows = ece(conf, correct, bins=bins)
    return {
        "model": name, "n": int(len(correct)),
        "ece": round(e, 4), "brier": round(brier(conf, correct), 4),
        "auroc": round(auroc(conf, correct), 4),
        "conf_mean": round(float(torch.as_tensor(conf).float().mean()), 4),
        "acc_overall": round(float(torch.as_tensor(correct).float().mean()), 4),
        "abstention": abstention_curve(conf, correct, THRS),
        "reliability": rows,
    }


def main():
    ck = torch.load(POSITIONS, map_location="cpu", weights_only=False)
    n = int(ck["n"])
    d = {"n": n, "p_base": ck["p_base"].float(), "p_mem": ck["p_mem"].float(),
         "tgt": ck["tgt"].long(), "max_sim": ck["max_sim"].float(),
         "sim_margin": ck["sim_margin"].float()}
    p_mix = 0.8 * d["p_base"] + 0.2 * d["p_mem"]
    correct = (p_mix.argmax(-1) == d["tgt"])
    feats_all = ConfidenceMonitor.features(d["p_base"], d["p_mem"], d["max_sim"],
                                           d["sim_margin"], alpha=0.2)
    base_ent = norm_entropy(d["p_base"])
    base_mar = top2_margin(d["p_base"])
    heur = (1.0 - base_ent).clamp(0.0, 1.0)
    ms = d["max_sim"].clamp(0.0, 1.0)
    base_cols = torch.stack([base_ent, base_mar], dim=-1)

    idx = torch.arange(n)
    b1 = idx < BOOK1_N
    b2 = ~b1
    out = {"n": n, "book1_n": BOOK1_N, "book2_n": int(b2.sum()),
           "correct_rate": round(float(correct.float().mean()), 4),
           "features": list(CONF_FEATURES),
           "heuristic_uncalibrated_pooled": {
               "peaked_1-entropy": metrics("peaked_1-entropy", heur, correct),
               "max_sim": metrics("max_sim", ms, correct)},
           "folds": {}}

    def fit_eval(tr, ev, cols=None, kind="monitor_all"):
        f_tr = feats_all[tr] if cols is None else feats_all[tr][:, cols]
        f_ev = feats_all[ev] if cols is None else feats_all[ev][:, cols]
        mon = ConfidenceMonitor.fit(f_tr, correct[tr], l2=1e-2, steps=500, lr=0.2)
        c_ev = mon.predict(f_ev)
        return mon, c_ev

    # ---- honest cross-book folds --------------------------------------------
    for tr_name, tr, ev_name, ev in (("b1", b1, "b2", b2), ("b2", b2, "b1", b1)):
        mon, c_all = fit_eval(tr, ev)
        _, c_base = fit_eval(tr, ev, cols=[0, 1])
        out["folds"][f"{tr_name}->{ev_name}"] = {
            "monitor_all": metrics("monitor_all", c_all, correct[ev]),
            "monitor_base_only": metrics("monitor_base_only", c_base, correct[ev]),
            "heuristic_peaked": metrics("peaked_1-entropy", heur[ev], correct[ev]),
            "episodic_maxsim": metrics("max_sim", ms[ev], correct[ev]),
            "monitor_w": mon.state()["w"], "monitor_b": mon.state()["b"],
        }

    # ---- 5-fold pooled cross-validation (shuffled, seed 0) -------------------
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=g)
    folds = torch.chunk(perm, 5)
    cv = {"monitor_all": [], "monitor_base_only": [], "monitor_sim_only": []}
    for k in range(5):
        ev = torch.zeros(n, dtype=torch.bool)
        ev[folds[k]] = True
        tr = ~ev
        for key, cols in (("monitor_all", None), ("monitor_base_only", [0, 1]),
                          ("monitor_sim_only", [5, 6])):
            f_tr = feats_all[tr] if cols is None else feats_all[tr][:, cols]
            f_ev = feats_all[ev] if cols is None else feats_all[ev][:, cols]
            mon = ConfidenceMonitor.fit(f_tr, correct[tr], l2=1e-2, steps=500, lr=0.2)
            c = mon.predict(f_ev)
            e, _ = ece(c, correct[ev], bins=10)
            cv[key].append({"ece": round(e, 4),
                            "brier": round(brier(c, correct[ev]), 4),
                            "auroc": round(auroc(c, correct[ev]), 4),
                            "acc": round(float(correct[ev].float().mean()), 4)})
    out["cv5"] = {}
    for key, rows in cv.items():
        out["cv5"][key] = {m: round(sum(r[m] for r in rows) / len(rows), 4)
                           for m in ("ece", "brier", "auroc", "acc")}
    # uncalibrated heuristic under the same CV splits
    rows = []
    for k in range(5):
        ev = torch.zeros(n, dtype=torch.bool); ev[folds[k]] = True
        e, _ = ece(heur[ev], correct[ev], bins=10)
        rows.append({"ece": round(e, 4), "brier": round(brier(heur[ev], correct[ev]), 4),
                     "auroc": round(auroc(heur[ev], correct[ev]), 4)})
    out["cv5"]["heuristic_peaked"] = {m: round(sum(r[m] for r in rows) / 5, 4)
                                      for m in ("ece", "brier", "auroc")}

    # ---- pooled monitor fit (saved for use in chat / live) -------------------
    mon = ConfidenceMonitor.fit(feats_all, correct, l2=1e-2, steps=500, lr=0.2)
    c = mon.predict(feats_all)
    pooled = metrics("monitor_all_pooled_insample", c, correct)
    out["pooled_fit"] = pooled
    out["pooled_w"] = mon.state()
    # accuracy at fixed coverage levels (answered subset) for abstention
    order = torch.argsort(c, descending=True)
    cov_rows = []
    for q in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        k = max(1, int(round(n * q)))
        sel = order[:k]
        cov_rows.append({"coverage": q,
                         "conf_threshold": round(float(c[sel][-1]), 4),
                         "acc_answered": round(float(correct[sel].float().mean()), 4)})
    out["abstention_by_coverage"] = cov_rows
    out["accuracy_overall"] = round(float(correct.float().mean()), 4)
    mon.save(MODEL, extra={"trained_on": "gate_positions.pt benchmark v1 books 1-2 (in-sample fit)",
                           "n": n, "cv5": out["cv5"]["monitor_all"],
                           "ece_pooled": pooled["ece"]})

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[confidence] n={n} acc={out['correct_rate']*100:.2f}% | CV5 monitor_all "
          f"{out['cv5']['monitor_all']} | base_only {out['cv5']['monitor_base_only']}")
    print(f"[confidence] CV5 heuristic_peaked {out['cv5']['heuristic_peaked']} | "
          f"pooled in-sample ECE {pooled['ece']:.4f} AUROC {pooled['auroc']:.4f}")
    for k, f in out["folds"].items():
        print(f"[fold {k}] monitor_all ECE {f['monitor_all']['ece']:.4f} "
              f"AUROC {f['monitor_all']['auroc']:.4f} | base_only ECE "
              f"{f['monitor_base_only']['ece']:.4f} | peaked ECE {f['heuristic_peaked']['ece']:.4f} "
              f"AUROC {f['heuristic_peaked']['auroc']:.4f}")
    print(f"[abstention] overall acc {out['accuracy_overall']*100:.2f}% | " +
          " | ".join(f"cov {r['coverage']:.0%} thr {r['conf_threshold']:.3f} acc {r['acc_answered']*100:.2f}%"
                     for r in cov_rows))
    print(f"[done] wrote {OUT}, {MODEL}")


if __name__ == "__main__":
    main()
